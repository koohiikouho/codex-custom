//! Custom long-horizon compaction helpers:
//! - #5: Post-compaction `InputImage` stripping so retained history stays flat.
//! - #6: Local compaction model override (cross-model sanitization + reasoning effort)
//!   and optional external OpenAI-compatible `/v1/chat/completions` summarizer (0% ChatGPT quota).

use std::sync::Arc;
use std::time::Duration;

use crate::session::session::Session;
use crate::session::turn_context::TurnContext;
use codex_async_utils::OrCancelExt;
use codex_context_fragments::AnnotatedContent;
use codex_context_fragments::set_annotated_content;
use codex_context_fragments::to_annotated_content;
use codex_history::ResponseItemEnvelope;
use codex_http_client::ClientRouteClass;
use codex_protocol::error::CodexErr;
use codex_protocol::error::Result as CodexResult;
use codex_protocol::models::AgentMessageInputContent;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ContentItemKind;
use codex_protocol::models::FunctionCallOutputBody;
use codex_protocol::models::FunctionCallOutputContentItem;
use codex_protocol::models::ResponseItem;
use codex_protocol::openai_models::ModelInfo;
use codex_protocol::openai_models::ReasoningEffort;
use serde::Deserialize;
use serde::Serialize;
use tokio_util::sync::CancellationToken;

const IMAGE_OMITTED_PLACEHOLDER: &str = "[image omitted after compaction]";
const MICROCOMPACT_PLACEHOLDER: &str = "[Old tool output cleared on cold resume to save context]";
const EXTERNAL_SYSTEM_PROMPT: &str = "You are a concise, thorough conversation compactor for a coding agent. Preserve exact file paths, commands, decisions, errors, and next steps needed to continue seamlessly.";
const MAX_SINGLE_TOOL_OUTPUT_CHARS: usize = 8_000;

/// Transient turn-extension marker indicating the current pre-turn compaction was
/// triggered by a cold resume (prompt cache already expired), enabling `cold_resume_model`.
pub(crate) struct ColdResumeCompaction;

/// Clears stale tool outputs older than the newest `keep_recent` tool outputs when their
/// payload meets `min_chars` (or contains images). Returns how many tool outputs were cleared.
pub(crate) fn microcompact_stale_tool_outputs(
    items: &mut [ResponseItemEnvelope],
    keep_recent: usize,
    min_chars: usize,
) -> usize {
    let tool_output_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(idx, envelope)| {
            matches!(
                envelope.item,
                ResponseItem::FunctionCallOutput { .. } | ResponseItem::CustomToolCallOutput { .. }
            )
            .then_some(idx)
        })
        .collect();
    if tool_output_indices.len() <= keep_recent {
        return 0;
    }
    let stale_count = tool_output_indices.len() - keep_recent;
    let mut cleared = 0usize;
    for &idx in &tool_output_indices[..stale_count] {
        let envelope = &mut items[idx];
        let body = match &mut envelope.item {
            ResponseItem::FunctionCallOutput { output, .. }
            | ResponseItem::CustomToolCallOutput { output, .. } => &mut output.body,
            _ => continue,
        };
        let should_clear = match body {
            FunctionCallOutputBody::Text(text) => {
                text.len() >= min_chars && text != MICROCOMPACT_PLACEHOLDER
            }
            FunctionCallOutputBody::ContentItems(parts) => {
                let already_cleared = matches!(
                    parts.as_slice(),
                    [FunctionCallOutputContentItem::InputText { text }]
                        if text == MICROCOMPACT_PLACEHOLDER
                );
                if already_cleared {
                    false
                } else {
                    let has_media = parts.iter().any(|part| {
                        matches!(
                            part,
                            FunctionCallOutputContentItem::InputImage { .. }
                                | FunctionCallOutputContentItem::InputAudio { .. }
                        )
                    });
                    let total_chars: usize = parts
                        .iter()
                        .map(|part| match part {
                            FunctionCallOutputContentItem::InputText { text } => text.len(),
                            _ => 0,
                        })
                        .sum();
                    has_media || total_chars >= min_chars
                }
            }
        };
        if should_clear {
            *body = FunctionCallOutputBody::Text(MICROCOMPACT_PLACEHOLDER.to_string());
            if let Some(metadata) = &mut envelope.metadata {
                metadata.mark_retained_sources_incomplete();
            }
            cleared += 1;
        }
    }
    cleared
}

/// Returns true when compaction reclaimed at least `min_reduction_percent` of `tokens_before`.
pub(crate) fn compaction_reclaimed_enough(
    tokens_before: i64,
    tokens_after: i64,
    min_reduction_percent: u8,
) -> bool {
    if tokens_before <= 0 || min_reduction_percent == 0 {
        return true;
    }
    let reclaimed = tokens_before.saturating_sub(tokens_after).max(0);
    i128::from(reclaimed) * 100 >= i128::from(tokens_before) * i128::from(min_reduction_percent)
}

/// Strips `InputImage` items (and adjacent `<image>` / `</image>` labels) from retained
/// history envelopes so old images do not inflate the post-compaction token floor.
pub(crate) fn strip_images_from_compacted_history(items: &mut [ResponseItemEnvelope]) {
    for envelope in items {
        strip_images_from_envelope(envelope);
    }
}

fn strip_images_from_envelope(envelope: &mut ResponseItemEnvelope) {
    match &mut envelope.item {
        ResponseItem::Message { content, .. } => {
            if !content
                .iter()
                .any(|item| matches!(item, ContentItem::InputImage { .. }))
            {
                return;
            }
            let Some(annotated) = to_annotated_content(&mut envelope.item) else {
                return;
            };
            let mut drop_mask = vec![false; annotated.len()];
            for (idx, part) in annotated.iter().enumerate() {
                if matches!(part.content(), ContentItem::InputImage { .. }) {
                    let range = crate::compact_remote_v2::media_range(&annotated, idx);
                    for slot in &mut drop_mask[range] {
                        *slot = true;
                    }
                }
            }
            let mut kept: Vec<AnnotatedContent> = annotated
                .into_iter()
                .enumerate()
                .filter_map(|(idx, part)| (!drop_mask[idx]).then_some(part))
                .collect();
            if kept.is_empty() {
                kept.push(AnnotatedContent::new(
                    ContentItem::InputText {
                        text: IMAGE_OMITTED_PLACEHOLDER.to_string(),
                    },
                    ContentItemKind("unknown".to_string()),
                ));
            }
            let _ = set_annotated_content(&mut envelope.item, kept);
            if let Some(metadata) = &mut envelope.metadata {
                metadata.mark_retained_sources_incomplete();
            }
        }
        ResponseItem::FunctionCallOutput { output, .. }
        | ResponseItem::CustomToolCallOutput { output, .. } => {
            if let FunctionCallOutputBody::ContentItems(content_items) = &mut output.body
                && content_items
                    .iter()
                    .any(|item| matches!(item, FunctionCallOutputContentItem::InputImage { .. }))
            {
                content_items.retain(|item| {
                    !matches!(item, FunctionCallOutputContentItem::InputImage { .. })
                });
                if content_items.is_empty() {
                    content_items.push(FunctionCallOutputContentItem::InputText {
                        text: IMAGE_OMITTED_PLACEHOLDER.to_string(),
                    });
                }
                if let Some(metadata) = &mut envelope.metadata {
                    metadata.mark_retained_sources_incomplete();
                }
            }
        }
        _ => {}
    }
}

/// Removes model-bound encrypted items and encrypted payloads before sending history
/// from one model (e.g. `gpt-6.3-astra`) to a different compaction model (e.g. `gpt-6.2-sol`).
pub(crate) fn sanitize_prompt_items_for_cross_model_compaction(items: &mut Vec<ResponseItem>) {
    items.retain_mut(|item| match item {
        ResponseItem::Reasoning { .. }
        | ResponseItem::Compaction { .. }
        | ResponseItem::ContextCompaction { .. } => false,
        ResponseItem::Message {
            encrypted_content, ..
        } => {
            *encrypted_content = None;
            true
        }
        ResponseItem::FunctionCall {
            encrypted_content,
            encrypted_function_args,
            ..
        } => {
            *encrypted_content = None;
            *encrypted_function_args = None;
            true
        }
        ResponseItem::AgentMessage { content, .. } => {
            content.retain(|part| !matches!(part, AgentMessageInputContent::EncryptedContent { .. }));
            !content.is_empty()
        }
        ResponseItem::FunctionCallOutput { output, .. }
        | ResponseItem::CustomToolCallOutput { output, .. } => {
            if let FunctionCallOutputBody::ContentItems(content_items) = &mut output.body {
                content_items.retain(|part| {
                    !matches!(part, FunctionCallOutputContentItem::EncryptedContent { .. })
                });
            }
            true
        }
        _ => true,
    });
}

/// Resolves the compaction model override and a cheap supported reasoning effort when
/// `[compaction].model` (or `[compaction].cold_resume_model` during cold resume) is configured.
pub(crate) async fn resolve_compaction_model_and_effort(
    sess: &Session,
    turn_context: &TurnContext,
) -> Option<(Arc<ModelInfo>, Option<ReasoningEffort>)> {
    let is_cold_resume = turn_context
        .extension_data
        .get::<ColdResumeCompaction>()
        .is_some();
    let model_slug = if is_cold_resume {
        turn_context
            .config
            .compaction
            .cold_resume_model
            .as_deref()
            .or(turn_context.config.compaction.model.as_deref())
    } else {
        turn_context.config.compaction.model.as_deref()
    }?;
    let catalog_model = sess
        .services
        .models_manager
        .get_model_info(model_slug, &turn_context.config.to_models_manager_config())
        .await;
    let model_info = catalog_model.model;
    let supported: Vec<ReasoningEffort> = model_info
        .supported_reasoning_levels
        .iter()
        .map(|preset| preset.effort.clone())
        .collect();
    let effort = if let Some(requested) = &turn_context.config.compaction.reasoning_effort {
        if supported.is_empty() || supported.contains(requested) {
            Some(requested.clone())
        } else {
            choose_cheap_reasoning_effort(&supported, model_info.default_reasoning_level.clone())
        }
    } else {
        choose_cheap_reasoning_effort(&supported, model_info.default_reasoning_level.clone())
    };
    Some((model_info, effort))
}

fn choose_cheap_reasoning_effort(
    supported: &[ReasoningEffort],
    default_level: Option<ReasoningEffort>,
) -> Option<ReasoningEffort> {
    if supported.contains(&ReasoningEffort::Low) {
        Some(ReasoningEffort::Low)
    } else if supported.contains(&ReasoningEffort::None) {
        Some(ReasoningEffort::None)
    } else {
        supported.first().cloned().or(default_level)
    }
}

pub(crate) fn resolve_external_chat_completions_url(raw: &str) -> String {
    let trimmed = raw.trim();
    let without_trailing = trimmed.trim_end_matches('/');
    if without_trailing.ends_with("/v1") {
        format!("{without_trailing}/chat/completions")
    } else {
        trimmed.to_string()
    }
}

#[derive(Serialize)]
struct ChatCompletionsRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage>,
    stream: bool,
}

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Deserialize)]
struct ChatCompletionsResponse {
    id: Option<String>,
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: Option<ChatMessageContent>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChatMessageContent {
    Text(String),
    Parts(Vec<ChatContentPart>),
}

#[derive(Deserialize)]
struct ChatContentPart {
    text: Option<String>,
}

impl ChatMessageContent {
    fn into_text(self) -> String {
        match self {
            Self::Text(text) => text,
            Self::Parts(parts) => parts
                .into_iter()
                .filter_map(|part| part.text)
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

/// Calls an external OpenAI-compatible `/v1/chat/completions` endpoint to produce a
/// compaction summary without consuming ChatGPT/OpenAI quota.
pub(crate) async fn summarize_with_external_endpoint(
    turn_context: &TurnContext,
    history_items: &[ResponseItem],
    summarization_prompt: &str,
    cancellation: &CancellationToken,
) -> CodexResult<(String, String)> {
    let compaction = &turn_context.config.compaction;
    let raw_endpoint = compaction.external_endpoint.as_deref().ok_or_else(|| {
        CodexErr::InvalidRequest("compaction.external_endpoint is not configured".to_string())
    })?;
    let model = compaction.external_model.as_deref().ok_or_else(|| {
        CodexErr::InvalidRequest("compaction.external_model is not configured".to_string())
    })?;
    let endpoint_url = resolve_external_chat_completions_url(raw_endpoint);
    let bearer_token = match compaction.external_api_key_env.as_deref() {
        Some(env_name) => {
            let value = std::env::var(env_name).map_err(|_| {
                CodexErr::InvalidRequest(format!(
                    "compaction.external_api_key_env `{env_name}` is not set in the environment"
                ))
            })?;
            let trimmed = value.trim();
            if trimmed.is_empty() {
                return Err(CodexErr::InvalidRequest(format!(
                    "compaction.external_api_key_env `{env_name}` is empty"
                )));
            }
            Some(trimmed.to_string())
        }
        None => None,
    };

    let transcript = render_history_transcript(history_items, compaction.external_max_input_chars);
    let user_content = format!(
        "Here is the conversation transcript to compact:\n\n<transcript>\n{transcript}\n</transcript>\n\n{summarization_prompt}"
    );
    let body = ChatCompletionsRequest {
        model,
        messages: vec![
            ChatMessage {
                role: "system",
                content: EXTERNAL_SYSTEM_PROMPT.to_string(),
            },
            ChatMessage {
                role: "user",
                content: user_content,
            },
        ],
        stream: false,
    };

    let client = turn_context
        .config
        .http_client_factory()
        .build_client(&endpoint_url, ClientRouteClass::Other)
        .map_err(|err| {
            CodexErr::Stream(format!(
                "failed to construct HTTP client for external compaction: {err}"
            ))
        })?;
    let mut request = client
        .post(&endpoint_url)
        .timeout(Duration::from_secs(compaction.external_timeout_secs))
        .json(&body);
    if let Some(token) = bearer_token {
        request = request.bearer_auth(token);
    }

    let response = request
        .send()
        .or_cancel(cancellation)
        .await?
        .map_err(|err| CodexErr::Stream(format!("external compaction request failed: {err}")))?;
    let status = response.status();
    let response_text = response
        .text()
        .or_cancel(cancellation)
        .await?
        .map_err(|err| {
            CodexErr::Stream(format!(
                "failed to read external compaction response body: {err}"
            ))
        })?;
    if !status.is_success() {
        let preview = truncate_chars(&response_text, 500);
        return Err(CodexErr::Stream(format!(
            "external compaction endpoint returned HTTP {status}: {preview}"
        )));
    }
    let parsed: ChatCompletionsResponse = serde_json::from_str(&response_text).map_err(|err| {
        CodexErr::Stream(format!(
            "failed to parse external compaction JSON response: {err}"
        ))
    })?;
    let summary = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content)
        .map(ChatMessageContent::into_text)
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .ok_or_else(|| {
            CodexErr::Stream("external compaction endpoint returned an empty summary".to_string())
        })?;
    let response_id = parsed
        .id
        .filter(|id| !id.trim().is_empty())
        .unwrap_or_else(|| "external-compaction".to_string());
    Ok((summary, response_id))
}

pub(crate) fn render_history_transcript(items: &[ResponseItem], max_chars: usize) -> String {
    let mut sections = Vec::new();
    for item in items {
        match item {
            ResponseItem::Message { role, content, .. } => {
                let mut parts = Vec::new();
                for part in content {
                    match part {
                        ContentItem::InputText { text } | ContentItem::OutputText { text, .. } => {
                            if !text.trim().is_empty() {
                                parts.push(text.as_str());
                            }
                        }
                        ContentItem::InputImage { .. } => parts.push("[image]"),
                        ContentItem::InputAudio { .. } => parts.push("[audio]"),
                    }
                }
                if !parts.is_empty() {
                    let header = role.to_ascii_uppercase();
                    sections.push(format!("[{header}]\n{}", parts.join("\n")));
                }
            }
            ResponseItem::FunctionCall {
                name, arguments, ..
            } => {
                let args = truncate_chars(arguments, MAX_SINGLE_TOOL_OUTPUT_CHARS);
                sections.push(format!("[TOOL CALL: {name}]\n{args}"));
            }
            ResponseItem::CustomToolCall { name, input, .. } => {
                let args = truncate_chars(input, MAX_SINGLE_TOOL_OUTPUT_CHARS);
                sections.push(format!("[TOOL CALL: {name}]\n{args}"));
            }
            ResponseItem::FunctionCallOutput { output, name, .. }
            | ResponseItem::CustomToolCallOutput { output, name, .. } => {
                let rendered = match &output.body {
                    FunctionCallOutputBody::Text(text) => {
                        truncate_chars(text, MAX_SINGLE_TOOL_OUTPUT_CHARS)
                    }
                    FunctionCallOutputBody::ContentItems(items) => {
                        let joined = items
                            .iter()
                            .map(|item| match item {
                                FunctionCallOutputContentItem::InputText { text } => text.as_str(),
                                FunctionCallOutputContentItem::InputImage { .. } => "[image]",
                                FunctionCallOutputContentItem::InputAudio { .. } => "[audio]",
                                FunctionCallOutputContentItem::EncryptedContent { .. } => "",
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        truncate_chars(&joined, MAX_SINGLE_TOOL_OUTPUT_CHARS)
                    }
                };
                if !rendered.trim().is_empty() {
                    let label = name.as_deref().unwrap_or("tool");
                    sections.push(format!("[TOOL OUTPUT: {label}]\n{rendered}"));
                }
            }
            ResponseItem::AgentMessage {
                author, content, ..
            } => {
                let text = content
                    .iter()
                    .filter_map(|part| match part {
                        AgentMessageInputContent::InputText { text } => Some(text.as_str()),
                        AgentMessageInputContent::EncryptedContent { .. } => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.trim().is_empty() {
                    sections.push(format!("[AGENT {author}]\n{text}"));
                }
            }
            _ => {}
        }
    }

    let joined = sections.join("\n\n");
    if joined.len() <= max_chars {
        return joined;
    }

    let prefix = "[... earlier transcript truncated to fit external summarizer budget ...]\n\n";
    let tail_budget = max_chars.saturating_sub(prefix.len());
    let start = joined.len().saturating_sub(tail_budget);
    let mut safe_start = start;
    while safe_start < joined.len() && !joined.is_char_boundary(safe_start) {
        safe_start += 1;
    }
    format!("{prefix}{}", &joined[safe_start..])
}

fn truncate_chars(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...[truncated]", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use codex_protocol::models::FunctionCallOutputPayload;
    use codex_protocol::models::ImageReference;
    use codex_protocol::models::InternalChatMessageMetadataPassthrough;
    use pretty_assertions::assert_eq;

    #[test]
    fn strip_images_removes_message_images_and_adjacent_tags() {
        let mut envelopes = vec![ResponseItemEnvelope::new(ResponseItem::Message {
            id: None,
            status: None,
            encrypted_content: None,
            role: "user".to_string(),
            content: vec![
                ContentItem::InputText {
                    text: "look at this".to_string(),
                },
                ContentItem::InputText {
                    text: "<image>".to_string(),
                },
                ContentItem::InputImage {
                    image: ImageReference::Inline {
                        image_url: Arc::from("data:image/png;base64,AAAA"),
                    },
                    detail: None,
                },
                ContentItem::InputText {
                    text: "</image>".to_string(),
                },
                ContentItem::InputText {
                    text: "and fix the button".to_string(),
                },
            ],
            phase: None,
            internal_chat_message_metadata_passthrough: Some(
                InternalChatMessageMetadataPassthrough {
                    content_item_kinds: Some(vec![
                        ContentItemKind("user.text".to_string()),
                        ContentItemKind("image.open".to_string()),
                        ContentItemKind("user.image".to_string()),
                        ContentItemKind("image.close".to_string()),
                        ContentItemKind("user.text".to_string()),
                    ]),
                    ..Default::default()
                },
            ),
        })];

        strip_images_from_compacted_history(&mut envelopes);

        let ResponseItem::Message { content, .. } = &envelopes[0].item else {
            panic!("expected message");
        };
        assert_eq!(
            content,
            &vec![
                ContentItem::InputText {
                    text: "look at this".to_string(),
                },
                ContentItem::InputText {
                    text: "and fix the button".to_string(),
                },
            ]
        );
    }

    #[test]
    fn strip_images_replaces_image_only_message_and_tool_output_with_placeholder() {
        let mut envelopes = vec![
            ResponseItemEnvelope::new(ResponseItem::Message {
                id: None,
                status: None,
                encrypted_content: None,
                role: "user".to_string(),
                content: vec![ContentItem::InputImage {
                    image: ImageReference::Inline {
                        image_url: Arc::from("data:image/png;base64,AAAA"),
                    },
                    detail: None,
                }],
                phase: None,
                internal_chat_message_metadata_passthrough: None,
            }),
            ResponseItemEnvelope::new(ResponseItem::FunctionCallOutput {
                id: None,
                call_id: Some("call_1".to_string()),
                name: Some("view_image".to_string()),
                namespace: None,
                output: FunctionCallOutputPayload::from_content_items(vec![
                    FunctionCallOutputContentItem::InputImage {
                        image: ImageReference::Inline {
                            image_url: Arc::from("data:image/png;base64,BBBB"),
                        },
                        detail: None,
                    },
                ]),
                internal_chat_message_metadata_passthrough: None,
            }),
        ];

        strip_images_from_compacted_history(&mut envelopes);

        let ResponseItem::Message { content, .. } = &envelopes[0].item else {
            panic!("expected message");
        };
        assert_eq!(
            content,
            &vec![ContentItem::InputText {
                text: IMAGE_OMITTED_PLACEHOLDER.to_string(),
            }]
        );
        let ResponseItem::FunctionCallOutput { output, .. } = &envelopes[1].item else {
            panic!("expected function call output");
        };
        assert_eq!(
            output.body,
            FunctionCallOutputBody::ContentItems(vec![FunctionCallOutputContentItem::InputText {
                text: IMAGE_OMITTED_PLACEHOLDER.to_string(),
            }])
        );
    }

    #[test]
    fn sanitize_cross_model_drops_encrypted_reasoning_and_compaction_and_clears_blobs() {
        let mut items = vec![
            ResponseItem::Compaction {
                id: None,
                encrypted_content: "opaque-astra".to_string(),
                internal_chat_message_metadata_passthrough: None,
            },
            ResponseItem::Reasoning {
                id: None,
                summary: Vec::new(),
                content: None,
                encrypted_content: Some("opaque-reasoning".to_string()),
                internal_chat_message_metadata_passthrough: None,
            },
            ResponseItem::Message {
                id: None,
                status: None,
                encrypted_content: Some("opaque-msg".to_string()),
                role: "user".to_string(),
                content: vec![ContentItem::InputText {
                    text: "hello".to_string(),
                }],
                phase: None,
                internal_chat_message_metadata_passthrough: None,
            },
            ResponseItem::FunctionCall {
                id: None,
                status: None,
                encrypted_content: Some("opaque-fc".to_string()),
                name: "shell".to_string(),
                namespace: None,
                arguments: "{}".to_string(),
                call_id: "c1".to_string(),
                encrypted_function_args: Some(vec!["opaque-args".to_string()]),
                internal_chat_message_metadata_passthrough: None,
            },
        ];

        sanitize_prompt_items_for_cross_model_compaction(&mut items);

        assert_eq!(items.len(), 2);
        assert!(matches!(
            &items[0],
            ResponseItem::Message {
                encrypted_content: None,
                ..
            }
        ));
        assert!(matches!(
            &items[1],
            ResponseItem::FunctionCall {
                encrypted_content: None,
                encrypted_function_args: None,
                ..
            }
        ));
    }

    #[test]
    fn resolve_external_url_appends_chat_completions_only_for_v1_base() {
        assert_eq!(
            resolve_external_chat_completions_url("http://127.0.0.1:8317/v1"),
            "http://127.0.0.1:8317/v1/chat/completions"
        );
        assert_eq!(
            resolve_external_chat_completions_url("http://127.0.0.1:8317/v1/"),
            "http://127.0.0.1:8317/v1/chat/completions"
        );
        assert_eq!(
            resolve_external_chat_completions_url("http://127.0.0.1:8317/v1/chat/completions"),
            "http://127.0.0.1:8317/v1/chat/completions"
        );
    }

    #[test]
    fn render_history_transcript_truncates_oldest_prefix_when_over_budget() {
        let items = vec![
            ResponseItem::Message {
                id: None,
                status: None,
                encrypted_content: None,
                role: "user".to_string(),
                content: vec![ContentItem::InputText {
                    text: "A".repeat(200),
                }],
                phase: None,
                internal_chat_message_metadata_passthrough: None,
            },
            ResponseItem::Message {
                id: None,
                status: None,
                encrypted_content: None,
                role: "assistant".to_string(),
                content: vec![ContentItem::OutputText {
                    text: "FINAL_DECISION_MARKER".to_string(),
                    annotations: None,
                    logprobs: None,
                }],
                phase: None,
                internal_chat_message_metadata_passthrough: None,
            },
        ];

        let transcript = render_history_transcript(&items, 120);
        assert!(transcript.len() <= 120);
        assert!(transcript.contains("FINAL_DECISION_MARKER"));
    }

    #[test]
    fn microcompact_clears_only_stale_large_tool_outputs() {
        let make_tool_out = |call_id: &str, text: String| {
            ResponseItemEnvelope::new(ResponseItem::FunctionCallOutput {
                id: None,
                call_id: Some(call_id.to_string()),
                name: Some("shell".to_string()),
                namespace: None,
                output: FunctionCallOutputPayload::from_text(text),
                internal_chat_message_metadata_passthrough: None,
            })
        };
        let mut items = vec![
            make_tool_out("c1", "x".repeat(2_000)),
            make_tool_out("c2", "tiny".to_string()),
            make_tool_out("c3", "y".repeat(2_000)),
            make_tool_out("c4", "z".repeat(2_000)),
        ];

        let cleared = microcompact_stale_tool_outputs(&mut items, /*keep_recent*/ 2, 1_000);
        assert_eq!(cleared, 1);

        let body_text = |env: &ResponseItemEnvelope| match &env.item {
            ResponseItem::FunctionCallOutput { output, .. } => match &output.body {
                FunctionCallOutputBody::Text(t) => t.clone(),
                _ => String::new(),
            },
            _ => String::new(),
        };
        assert_eq!(body_text(&items[0]), MICROCOMPACT_PLACEHOLDER);
        assert_eq!(body_text(&items[1]), "tiny");
        assert_eq!(body_text(&items[2]), "y".repeat(2_000));
        assert_eq!(body_text(&items[3]), "z".repeat(2_000));
    }

    #[test]
    fn circuit_breaker_reduction_threshold_works() {
        assert!(compaction_reclaimed_enough(100_000, 80_000, 15));
        assert!(compaction_reclaimed_enough(100_000, 85_000, 15));
        assert!(!compaction_reclaimed_enough(100_000, 90_000, 15));
        assert!(!compaction_reclaimed_enough(100_000, 110_000, 15));
        assert!(compaction_reclaimed_enough(0, 0, 15));
    }
}
