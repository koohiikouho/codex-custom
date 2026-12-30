use super::*;
use crate::session::tests::make_session_and_context_with_auth_and_config_and_rx;
use crate::tools::context::ToolCallSource;
use crate::tools::context::ToolPayload;
use crate::tools::router::ToolCall;
use codex_code_mode::CellId;
use codex_features::Feature;
use codex_history::CodexHarnessMetadata;
use codex_history::ResponseItemEnvelope;
use codex_login::CodexAuth;
use codex_model_provider_info::ModelProviderInfo;
use codex_protocol::ResponseItemId;
use codex_protocol::models::ContentItemKind;
use codex_protocol::models::ContentItemMetadata;
use codex_protocol::models::DEFAULT_IMAGE_DETAIL;
use codex_protocol::models::ExecutedToolCall;
use codex_protocol::models::FunctionCallOutputPayload;
use codex_protocol::models::ImageReference;
use codex_protocol::models::InternalChatMessageMetadataPassthrough;
use codex_tools::ToolName;
use core_test_support::responses;
use core_test_support::skip_if_no_network;
use pretty_assertions::assert_eq;
use serde_json::json;
use test_case::test_case;

#[test_case(true; "metadata enabled")]
#[test_case(false; "metadata disabled after capture")]
#[tokio::test]
async fn local_compaction_retries_preserve_instructions_and_tool_metadata(
    metadata_enabled: bool,
) -> anyhow::Result<()> {
    skip_if_no_network!(Ok(()));
    let server = responses::start_mock_server().await;
    let provider = ModelProviderInfo::create_openai_provider(Some(format!("{}/v1", server.uri())));
    let (session, turn, _events) = make_session_and_context_with_auth_and_config_and_rx(
        CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        Vec::new(),
        move |config| {
            config.model = Some("gpt-5.2".to_string());
            config.compact_prompt = Some("Summarize the conversation.".to_string());
            config.model_provider = provider;
            config.model_provider.supports_websockets = false;
            config
                .features
                .enable(Feature::ExecutedToolCallMetadata)
                .expect("enable tool-call metadata");
        },
    )
    .await;

    // Retries trim the original prefix and early user messages.
    let mut items = vec![
        ContextualUserFragment::into(BaseInstructionsFragment("Window A".to_string())),
        user_message("First turn"),
        user_message("Rebuilt context"),
        user_message("Update the plan"),
    ];
    for index in 0..300 {
        let call_id = format!("direct-{index}");
        let arguments = json!({"plan": [{"step": "x".repeat(7 * 1024), "status": "completed"}]});
        assert!(serde_json::to_vec(&arguments)?.len() < 8 * 1024);
        items.push(ResponseItem::FunctionCall {
            status: None,
            encrypted_content: None,
            id: None,
            name: "update_plan".to_string(),
            namespace: None,
            arguments: arguments.to_string(),
            encrypted_function_args: None,
            call_id: call_id.clone(),
            internal_chat_message_metadata_passthrough: None,
        });
        let mut output = ResponseItem::FunctionCallOutput {
            id: None,
            call_id: Some(call_id),
            name: None,
            namespace: None,
            output: FunctionCallOutputPayload::from_text("Plan updated".to_string()),
            internal_chat_message_metadata_passthrough: Some(
                InternalChatMessageMetadataPassthrough {
                    turn_id: Some("metadata-canary".to_string()),
                    create_time: Some(123.into()),
                    ..Default::default()
                },
            ),
        };
        output.append_executed_tool_calls(vec![ExecutedToolCall::new(
            "update_plan".to_string(),
            arguments,
        )]);
        output.mark_tool_calls_complete();
        items.push(output);
    }
    let cell = CellId::new("local-compaction-cell".to_string());
    let nested_call = ExecutedToolCall::new("nested_tool".to_string(), json!({}));
    let recorder = &session.services.executed_tool_calls;
    recorder.start_cell(&cell, "exec");
    recorder.record_tool_call(
        &session,
        &ToolCall {
            tool_name: ToolName::plain("nested_tool"),
            call_id: "nested".into(),
            payload: ToolPayload::Function {
                arguments: "{}".to_string(),
            },
            encrypted_function_args: None,
            native_call: None,
        },
        &ToolCallSource::CodeMode {
            cell_id: cell.as_str().to_string(),
            runtime_tool_call_id: "nested".to_string(),
        },
        &StepContext::for_test(Arc::clone(&turn)),
    );
    recorder.finish_cell_recording(&cell);
    items.push(serde_json::from_value(json!({
        "type": "custom_tool_call", "call_id": "exec", "name": "exec", "input": "",
    }))?);
    items.push(serde_json::from_value(json!({
        "type": "custom_tool_call_output", "call_id": "exec", "output": "done",
    }))?);
    session
        .record_conversation_items(&turn, turn.model_info(), &items)
        .await;
    let live_history = session.clone_history().await;
    let mut expected_code_mode_output = live_history
        .raw_items()
        .find(|item| matches!(item, ResponseItem::CustomToolCallOutput { .. }))
        .expect("Code Mode output recorded")
        .clone();
    if metadata_enabled {
        expected_code_mode_output.append_executed_tool_calls(vec![nested_call]);
        expected_code_mode_output.set_tool_call_cell_id("exec");
        expected_code_mode_output.mark_tool_calls_complete();
    }
    let outputs = live_history
        .raw_items()
        .filter_map(|item| match item {
            ResponseItem::FunctionCallOutput { .. } => Some(serde_json::to_value(item)),
            _ => None,
        })
        .collect::<serde_json::Result<Vec<_>>>()?;
    assert_eq!(outputs.len(), 300);
    let metadata_bytes: usize = outputs
        .iter()
        .map(|item| {
            serde_json::to_vec(&item["internal_chat_message_metadata_passthrough"])
                .unwrap()
                .len()
        })
        .sum();
    // Compaction does not rebudget source records as a normal inference request.
    // Passthrough bytes are also excluded from model token estimates.
    assert!(metadata_bytes > 2 * 1024 * 1024);

    if !metadata_enabled {
        let current_config = session.get_config().await;
        let mut config = current_config.as_ref().clone();
        config.features.disable(Feature::ExecutedToolCallMetadata)?;
        let _ = session.refresh_runtime_config(current_config, config).await;
    }

    let failed = responses::sse_failed("failed", "context_length_exceeded", "Context too long");
    let mock = responses::mount_sse_sequence(
        &server,
        vec![
            failed.clone(),
            failed,
            responses::sse(vec![
                responses::ev_assistant_message("summary", "The prior calls finished."),
                responses::ev_completed("compact-response"),
            ]),
        ],
    )
    .await;
    let step = session
        .capture_step_context(turn, &tokio_util::sync::CancellationToken::new())
        .await?;
    let world_state = Arc::new(
        session
            .build_world_state_for_step(&step, /*new_window*/ true)
            .await?,
    );
    // OpenAI identity keeps the client from removing passthrough for compatibility.
    run_compact_task(Arc::clone(&session), step, world_state).await?;

    let requests = mock.requests();
    assert_eq!(
        requests
            .iter()
            .map(|request| request.message_input_texts("developer").into_iter().next())
            .collect::<Vec<_>>(),
        [
            Some("Window A".to_string()),
            Some("Window A".to_string()),
            Some("Window A".to_string())
        ],
    );
    for request in &requests {
        assert!(request.inputs_of_type("compaction_trigger").is_empty());
        assert!(request.has_content_kinds(&["compaction.prompt"]));
        assert_eq!(
            request.custom_tool_call_output("exec"),
            serde_json::to_value(&expected_code_mode_output)?,
        );
    }
    for mut output in outputs {
        if !metadata_enabled {
            let metadata = output["internal_chat_message_metadata_passthrough"]
                .as_object_mut()
                .expect("source metadata");
            metadata.remove("executed_tool_calls");
            metadata.remove("tool_calls_complete");
        }
        let call_id = output["call_id"].as_str().expect("source call id");
        for request in &requests {
            let compact_output = request.function_call_output(call_id);
            assert_eq!(compact_output["output"], json!("Plan updated"));
            assert_eq!(
                compact_output["internal_chat_message_metadata_passthrough"],
                output["internal_chat_message_metadata_passthrough"]
            );
        }
    }
    let compacted_history = session.clone_history().await;
    let expected_summary = format!("{SUMMARY_PREFIX}\nThe prior calls finished.");
    assert!(compacted_history.raw_items().any(|item| {
        matches!(item, ResponseItem::Message { role, content, .. }
            if role == "user"
                && content_items_to_text(content).as_deref() == Some(expected_summary.as_str()))
    }));
    Ok(())
}

fn annotated(items: Vec<ResponseItem>) -> Vec<ResponseItemEnvelope> {
    items.into_iter().map(ResponseItemEnvelope::new).collect()
}

fn raw(items: Vec<ResponseItemEnvelope>) -> Vec<ResponseItem> {
    items
        .into_iter()
        .map(ResponseItemEnvelope::into_item)
        .collect()
}

fn user_message(text: &str) -> ResponseItem {
    ResponseItem::Message {
        status: None,
        encrypted_content: None,
        id: None,
        role: "user".to_string(),
        content: vec![ContentItem::InputText {
            text: text.to_string(),
        }],
        phase: None,
        internal_chat_message_metadata_passthrough: None,
    }
}

fn compacted_user_message<'a>(text: &str, original: &'a ResponseItem) -> CompactedUserMessage<'a> {
    CompactedUserMessage {
        message: text.to_string(),
        original,
        harness_metadata: None,
    }
}

fn compact_items(items: &[ResponseItemEnvelope], summary: &str) -> Vec<ResponseItemEnvelope> {
    build_compacted_history_with_limit(
        &Default::default(),
        items,
        summary,
        COMPACT_USER_MESSAGE_MAX_TOKENS,
        &FileAudioDurations::default(),
    )
}

#[tokio::test]
async fn extension_window_prefix_precedes_retained_turns_and_is_not_repeated() {
    use codex_extension_api::PreviousWorldStateSection;
    use codex_extension_api::RenderedWorldStateFragment;
    use codex_extension_api::WorldStateSectionContribution;

    let (session, turn) = crate::session::tests::make_session_and_context().await;
    let step = StepContext::for_test(Arc::new(turn));
    let mut world = WorldState::default();
    world.add_extension_section(
        WorldStateSectionContribution::new("example", |previous| {
            let fragment = (!matches!(previous, PreviousWorldStateSection::Known(_))).then(|| {
                RenderedWorldStateFragment::new(
                    "developer",
                    ("<example>", "</example>"),
                    codex_protocol::models::input_text("active policy"),
                )
            });
            (Some(json!("active policy")), fragment)
        })
        .with_window_prefix()
        .with_retained_fragment_matcher(|role, text| {
            role == "developer" && text == "<example>active policy</example>"
        }),
    );
    let retained = vec![user_message("earlier turn"), user_message("latest turn")];
    let (replacement, snapshot, _) =
        build_compaction_replacement_history(&session, &step, &world, annotated(retained.clone()))
            .await;
    let items = raw(replacement);
    let ResponseItem::Message { role, content, .. } = &items[0] else {
        panic!("expected a separate developer prefix");
    };
    assert_eq!(role, "developer");
    assert_eq!(
        content,
        &[codex_protocol::models::input_text(
            "<example>active policy</example>"
        )]
    );
    assert_eq!(items[1], retained[0]);
    assert!(
        world
            .render_history_diff(Some(&snapshot), &items)
            .1
            .is_empty()
    );
}

#[test]
fn content_items_to_text_joins_non_empty_segments() {
    let items = vec![
        ContentItem::InputText {
            text: "hello".to_string(),
        },
        ContentItem::OutputText {
            annotations: None,
            logprobs: None,
            text: String::new(),
        },
        ContentItem::OutputText {
            annotations: None,
            logprobs: None,
            text: "world".to_string(),
        },
    ];

    let joined = content_items_to_text(&items);

    assert_eq!(Some("hello\nworld".to_string()), joined);
}

#[test]
fn content_items_to_text_ignores_image_only_content() {
    let items = vec![ContentItem::InputImage {
        image: ImageReference::Inline {
            image_url: Arc::from("file://image.png"),
        },
        detail: Some(DEFAULT_IMAGE_DETAIL),
    }];

    let joined = content_items_to_text(&items);

    assert_eq!(None, joined);
}

#[test]
fn collect_user_messages_extracts_user_text_only() {
    let items = vec![
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: Some(ResponseItemId::with_suffix("msg", "assistant")),
            role: "assistant".to_string(),
            content: vec![ContentItem::OutputText {
                annotations: None,
                logprobs: None,
                text: "ignored".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: Some(ResponseItemId::with_suffix("msg", "user")),
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "first".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Other,
    ];

    let collected = collect_user_messages(&items);

    assert_eq!(vec![compacted_user_message("first", &items[1])], collected,);
}

#[test_case(json!([{"type": "input_text", "text": "first"}]), "first", true; "unchanged text")]
#[test_case(json!([
    {"type": "input_text", "text": "first"},
    {"type": "input_text", "text": ""},
    {"type": "input_text", "text": "second"}
]), "firstsecond", true; "text boundaries")]
#[test_case(json!([
    {"type": "input_text", "text": "first"},
    {"type": "input_image", "image_url": "file://image.png"}
]), "first", false; "omitted media")]
fn collect_annotated_user_messages_extracts_user_text_only(
    input_content: serde_json::Value,
    expected_text: &str,
    preserve_content: bool,
) {
    let source = json!({
        "id": {"message_id": "source", "turn_id": "turn", "role": "user"},
        "revision": "retained_revision", "complete": true,
    });
    let metadata: CodexHarnessMetadata = serde_json::from_value(json!({
        "retained_source": source, "guardian_sources": [source],
        "guardian_source_order_guidance": true, "user_input_order": 7,
    }))
    .unwrap();
    let mut item = user_message("first");
    if let ResponseItem::Message { content, .. } = &mut item {
        *content = serde_json::from_value(input_content).unwrap();
    }
    let items = vec![
        ResponseItemEnvelope {
            item: item.clone(),
            metadata: Some(metadata.clone()),
        },
        ResponseItemEnvelope::new(ResponseItem::Other),
    ];

    let collected: Vec<_> = annotated_user_messages(&items)
        .map(|(_, message)| message)
        .collect();

    if !preserve_content {
        item = user_message(expected_text);
        if let ResponseItem::Message {
            internal_chat_message_metadata_passthrough,
            ..
        } = &mut item
        {
            *internal_chat_message_metadata_passthrough =
                Some(InternalChatMessageMetadataPassthrough {
                    content_item_kinds: Some(vec![ContentItemKind("unknown".to_string())]),
                    ..Default::default()
                });
        }
    }
    let expected = ResponseItemEnvelope {
        item,
        metadata: Some(metadata),
    };
    assert_eq!(
        collected,
        vec![CompactedUserMessage {
            message: expected_text.to_owned(),
            original: &items[0].item,
            harness_metadata: items[0].metadata.as_ref(),
        }]
    );
    assert_eq!(
        compact_items(&items, "summary"),
        vec![
            expected,
            ResponseItemEnvelope::new(ContextualUserFragment::into(CompactionSummary::new(
                "summary"
            ))),
        ],
    );
}

#[test]
fn collect_user_messages_filters_session_prefix_entries() {
    let items = vec![
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: r#"# AGENTS.md instructions for project

<INSTRUCTIONS>
do things
</INSTRUCTIONS>"#
                    .to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "<ENVIRONMENT_CONTEXT>cwd=/tmp</ENVIRONMENT_CONTEXT>".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "real user message".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
    ];

    let collected = collect_user_messages(&items);

    assert_eq!(
        vec![compacted_user_message("real user message", &items[2])],
        collected
    );
}

#[test]
fn collect_user_messages_filters_legacy_warnings() {
    let items = vec![
        user_message(
            "Warning: The maximum number of unified exec processes you can keep open is 60 and you currently have 61 processes open. Reuse older processes or close them to prevent automatic pruning of old processes",
        ),
        user_message(
            "Warning: apply_patch was requested via exec_command. Use the apply_patch tool instead of exec_command.",
        ),
        user_message(
            "Warning: Your account was flagged for potentially high-risk cyber activity and this request was routed to gpt-5.2 as a fallback. To regain access to gpt-5.3-codex, apply for trusted access: https://chatgpt.com/cyber or learn more: https://developers.openai.com/codex/concepts/cyber-safety",
        ),
        user_message("real user message"),
    ];

    let collected = collect_user_messages(&items);

    assert_eq!(
        vec![compacted_user_message("real user message", &items[3])],
        collected
    );
}

#[test_case(1, None; "legacy")]
#[test_case(1, Some(vec![ContentItemMetadata::user()]); "user")]
#[test_case(2, Some(vec![ContentItemMetadata::user(); 2]); "multiple user parts")]
#[test_case(2, Some(vec![ContentItemMetadata::user(), ContentItemMetadata::harness()]); "mixed sources")]
#[test_case(1, Some(vec![ContentItemMetadata::default()]); "unknown")]
#[test_case(1, Some(vec![]); "missing entry")]
#[test_case(1, Some(vec![ContentItemMetadata::user(); 2]); "extra entry")]
fn build_token_limited_compacted_history_truncates_overlong_user_messages(
    content_parts: usize,
    attribution: Option<Vec<ContentItemMetadata>>,
) {
    // Use a small truncation limit so the test remains fast while still validating
    // that oversized user content is truncated.
    let max_tokens = 16;
    let big = "word ".repeat(200);
    let mut original = ResponseItemEnvelope::new(user_message(&big));
    if let ResponseItem::Message {
        content,
        internal_chat_message_metadata_passthrough,
        ..
    } = &mut original.item
    {
        *content = vec![ContentItem::InputText { text: big.clone() }; content_parts];
        *internal_chat_message_metadata_passthrough =
            Some(InternalChatMessageMetadataPassthrough {
                content_item_metadata: attribution.clone(),
                ..Default::default()
            });
    }
    original
        .item
        .set_id(Some(ResponseItemId::with_suffix("msg", "long-user")));
    original.metadata = Some(CodexHarnessMetadata::default());
    let history = super::build_compacted_history_with_limit(
        &Default::default(),
        std::slice::from_ref(&original),
        "SUMMARY",
        max_tokens,
        &FileAudioDurations::default(),
    );
    assert_eq!(history.len(), 2);

    let truncated_message = &history[0].item;
    let summary_message = &history[1].item;

    let truncated_text = match truncated_message {
        ResponseItem::Message {
            role,
            content,
            internal_chat_message_metadata_passthrough,
            ..
        } if role == "user" => {
            let source_at = |index| {
                attribution
                    .as_ref()
                    .and_then(|sources| sources.get(index))
                    .cloned()
                    .unwrap_or_default()
            };
            assert_eq!(
                content,
                &vec![
                    ContentItem::InputText {
                        text: big[..32].to_string()
                    },
                    ContentItem::InputText {
                        text: format!("…{} tokens truncated…", 250 * content_parts - max_tokens)
                    },
                    ContentItem::InputText {
                        text: big[big.len() - 32..].to_string()
                    },
                ]
            );
            assert_eq!(
                internal_chat_message_metadata_passthrough
                    .as_ref()
                    .unwrap()
                    .content_item_metadata,
                Some(vec![
                    source_at(0),
                    ContentItemMetadata::harness(),
                    source_at(content_parts - 1)
                ])
            );
            content_items_to_text(content).unwrap_or_default()
        }
        other => panic!("unexpected item in history: {other:?}"),
    };

    assert!(
        truncated_text.contains("tokens truncated"),
        "expected truncation marker in truncated user message"
    );
    assert!(
        !truncated_text.contains(&big),
        "truncated user message should not include the full oversized user text"
    );

    let summary_text = match summary_message {
        ResponseItem::Message { role, content, .. } if role == "user" => {
            content_items_to_text(content).unwrap_or_default()
        }
        other => panic!("unexpected item in history: {other:?}"),
    };
    assert_eq!(summary_text, "SUMMARY");
    assert_eq!(history[0].id(), original.id());
    assert_eq!(history[0].metadata, Some(CodexHarnessMetadata::default()));
    assert_eq!(history[1].metadata, None);
}

#[test]
fn local_compaction_keeps_an_ordinary_user_beside_a_pinned_user() {
    use codex_protocol::turn_input::InjectedResponseItem;
    use codex_protocol::turn_input::ItemRetention;

    let ordinary = ResponseItemEnvelope::new(user_message("abcd"));
    let pin = ResponseItemEnvelope::from(InjectedResponseItem {
        item: user_message("larger than the optional budget"),
        retention: ItemRetention::AlwaysInThread,
    });
    let items = [ordinary.clone(), pin.clone()];
    let compacted = build_compacted_history_with_limit(
        &Default::default(),
        &items,
        "summary",
        /*max_tokens*/ 1,
        &FileAudioDurations::default(),
    );
    assert_eq!(&compacted[..2], &[ordinary, pin]);
}

#[test]
fn build_token_limited_compacted_history_appends_summary_message() {
    let items = annotated(vec![user_message("first user message")]);
    let summary_text = "summary text";

    let history = compact_items(&items, summary_text);
    assert!(
        !history.is_empty(),
        "expected compacted history to include summary"
    );

    let last = history.last().expect("history should have a summary entry");
    let summary = match &last.item {
        ResponseItem::Message { role, content, .. } if role == "user" => {
            content_items_to_text(content).unwrap_or_default()
        }
        other => panic!("expected summary message, found {other:?}"),
    };
    assert_eq!(summary, summary_text);
}

#[test_case(false; "legacy")]
#[test_case(true; "attributed text with discarded media")]
fn build_compacted_history_preserves_user_message_passthrough_metadata(attributed: bool) {
    let original = serde_json::from_value(json!({
        "type": "message", "role": "user",
        "id": ResponseItemId::with_suffix("msg", "user"),
        "content": [
            {"type": "input_text", "text": "<image>"},
            {"type": "input_image", "image_url": "file://image.png"},
            {"type": "input_text", "text": "</image>"},
            {"type": "input_text", "text": "first user message"},
            {"type": "input_text", "text": "<audio>"},
            {"type": "input_audio", "file_id": "file-audio"},
            {"type": "input_text", "text": "</audio>"}
        ],
        "internal_chat_message_metadata_passthrough": {
            "turn_id": "turn-1",
            "content_item_kinds": ["unknown", "user.image", "unknown", "user.text", "unknown", "user.audio", "unknown"],
            "content_item_metadata": attributed.then(|| {
                let mut sources = vec![ContentItemMetadata::harness(); 7];
                sources[3] = ContentItemMetadata::user();
                sources
            })
        }
    }))
    .unwrap();
    let mut harness_metadata = CodexHarnessMetadata::default();
    harness_metadata
        .file_audio_transcripts
        .insert("file-audio".to_string(), "discarded speech".into());
    let original = ResponseItemEnvelope {
        item: original,
        metadata: Some(harness_metadata),
    };
    let history = compact_items(std::slice::from_ref(&original), "summary text");

    assert_eq!(
        history,
        vec![
            ResponseItemEnvelope {
                item: ResponseItem::Message {
                    encrypted_content: None,
                    status: None,
                    id: Some(ResponseItemId::with_suffix("msg", "user")),
                    role: "user".to_string(),
                    content: vec![ContentItem::InputText {
                        text: "first user message".to_string(),
                    }],
                    phase: None,
                    internal_chat_message_metadata_passthrough: Some(
                        InternalChatMessageMetadataPassthrough {
                            turn_id: Some("turn-1".to_string()),
                            content_item_kinds: Some(vec![ContentItemKind(
                                "user.text".to_string()
                            )]),
                            content_item_metadata: attributed
                                .then(|| vec![ContentItemMetadata::user()]),
                            ..Default::default()
                        },
                    ),
                },
                metadata: Some(CodexHarnessMetadata::default()),
            },
            ResponseItemEnvelope::new(ContextualUserFragment::into(CompactionSummary::new(
                "summary text",
            ))),
        ]
    );
}

#[test]
fn assemble_compaction_history_keeps_prefix_first_and_summary_last() {
    let prefix = ContextualUserFragment::into(crate::context::BaseInstructionsFragment(
        "base instructions".to_string(),
    ));
    let agent_completion = ResponseItem::AgentMessage {
        id: None,
        author: "child".to_string(),
        recipient: "parent".to_string(),
        content: vec![AgentMessageInputContent::InputText {
            text: "Message Type: FINAL_ANSWER\nPayload:\nchild completion".to_string(),
        }],
        internal_chat_message_metadata_passthrough: None,
    };
    let compacted_history = vec![
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "older user".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "latest user".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        agent_completion.clone(),
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: format!("{SUMMARY_PREFIX}\nsummary text"),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
    ];
    let initial_context = vec![ResponseItem::Message {
        status: None,
        encrypted_content: None,
        id: None,
        role: "developer".to_string(),
        content: vec![ContentItem::InputText {
            text: "fresh permissions".to_string(),
        }],
        phase: None,
        internal_chat_message_metadata_passthrough: None,
    }];

    let refreshed = raw(assemble_compaction_history(
        annotated(compacted_history),
        vec![prefix.clone()],
        initial_context,
    ));
    let expected = vec![
        prefix,
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "older user".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "fresh permissions".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "latest user".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        agent_completion,
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: format!("{SUMMARY_PREFIX}\nsummary text"),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
    ];
    assert_eq!(refreshed, expected);
}

#[test]
fn assemble_compaction_history_keeps_compaction_last() {
    let agent_task = ResponseItem::AgentMessage {
        id: None,
        author: "parent".to_string(),
        recipient: "child".to_string(),
        content: Vec::new(),
        internal_chat_message_metadata_passthrough: None,
    };
    let compacted_history = vec![
        agent_task.clone(),
        ResponseItem::Compaction {
            id: None,
            encrypted_content: "encrypted".to_string(),
            internal_chat_message_metadata_passthrough: None,
        },
    ];
    let initial_context = vec![ResponseItem::Message {
        status: None,
        encrypted_content: None,
        id: None,
        role: "developer".to_string(),
        content: vec![ContentItem::InputText {
            text: "fresh permissions".to_string(),
        }],
        phase: None,
        internal_chat_message_metadata_passthrough: None,
    }];

    let refreshed = raw(assemble_compaction_history(
        annotated(compacted_history),
        Vec::new(),
        initial_context,
    ));
    let expected = vec![
        ResponseItem::Message {
            status: None,
            encrypted_content: None,
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "fresh permissions".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        agent_task,
        ResponseItem::Compaction {
            id: None,
            encrypted_content: "encrypted".to_string(),
            internal_chat_message_metadata_passthrough: None,
        },
    ];
    assert_eq!(refreshed, expected);
}

#[test]
fn custom_compaction_caps_carryover_and_strips_images() {
    let mut history = ContextManager::default();
    let old_text = "old ".repeat(200);
    let recent_text = "recent prompt";
    let image_msg = ResponseItem::Message {
        status: None,
        encrypted_content: None,
        id: None,
        role: "user".to_string(),
        content: vec![
            ContentItem::InputText {
                text: recent_text.to_string(),
            },
            ContentItem::InputImage {
                image: ImageReference::Inline {
                    image_url: Arc::from("data:image/png;base64,AAAA"),
                },
                detail: None,
            },
        ],
        phase: None,
        internal_chat_message_metadata_passthrough: None,
    };
    history.replace(vec![user_message(&old_text), image_msg]);

    let compacted = build_compacted_history_with_options(
        &history,
        &format!("{SUMMARY_PREFIX}\ncompact summary"),
        /*max_tokens*/ 20,
        /*strip_images*/ true,
    );

    let items = raw(compacted);
    assert!(
        !items.iter().any(|item| matches!(
            item,
            ResponseItem::Message { content, .. }
                if content.iter().any(|part| matches!(part, ContentItem::InputImage { .. }))
        )),
        "expected all InputImage parts to be stripped"
    );
    let retained_text: String = items
        .iter()
        .filter_map(|item| match item {
            ResponseItem::Message { content, .. } => content_items_to_text(content),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(retained_text.contains(recent_text));
    assert!(retained_text.contains("compact summary"));
    assert!(
        !retained_text.contains(&old_text),
        "expected old user text to be truncated/dropped under tight carryover budget"
    );
}

#[tokio::test]
async fn local_compaction_routes_to_external_openai_compatible_endpoint() -> anyhow::Result<()> {
    skip_if_no_network!(Ok(()));
    use wiremock::Mock;
    use wiremock::MockServer;
    use wiremock::ResponseTemplate;
    use wiremock::matchers::method;
    use wiremock::matchers::path;

    let external_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-external-1",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "External summary preserving key facts."
                },
                "finish_reason": "stop"
            }]
        })))
        .expect(1)
        .mount(&external_server)
        .await;

    // OpenAI mock server should receive ZERO requests when external endpoint succeeds.
    let openai_server = responses::start_mock_server().await;
    let provider =
        ModelProviderInfo::create_openai_provider(Some(format!("{}/v1", openai_server.uri())));
    let external_url = format!("{}/v1", external_server.uri());
    let (session, turn, _events) = make_session_and_context_with_auth_and_config_and_rx(
        CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        Vec::new(),
        move |config| {
            config.model = Some("gpt-5.2".to_string());
            config.model_provider = provider;
            config.model_provider.supports_websockets = false;
            config.compaction.force_local = true;
            config.compaction.external_endpoint = Some(external_url);
            config.compaction.external_model = Some("mistral-small-latest".to_string());
            config.compaction.external_timeout_secs = 30;
            config.compaction.external_max_input_chars = 50_000;
            config.compaction.retained_message_token_budget = Some(6_000);
            config.compaction.strip_images = true;
        },
    )
    .await;

    session
        .record_conversation_items(
            &turn,
            turn.model_info(),
            &[
                user_message("Investigate compaction drain"),
                ResponseItem::Message {
                    status: None,
                    encrypted_content: None,
                    id: None,
                    role: "assistant".to_string(),
                    content: vec![ContentItem::OutputText {
                        text: "Found 64K carryover budget.".to_string(),
                        annotations: None,
                        logprobs: None,
                    }],
                    phase: None,
                    internal_chat_message_metadata_passthrough: None,
                },
            ],
        )
        .await;

    let step = session
        .capture_step_context(turn, &tokio_util::sync::CancellationToken::new())
        .await?;
    let world_state = Arc::new(
        session
            .build_world_state_for_step(&step, /*new_window*/ true)
            .await?,
    );
    run_compact_task(Arc::clone(&session), step, world_state).await?;

    let history = session.clone_history().await;
    let joined: String = history
        .raw_items()
        .filter_map(|item| match item {
            ResponseItem::Message { content, .. } => content_items_to_text(content),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("External summary preserving key facts."));
    Ok(())
}

#[tokio::test]
async fn local_compaction_uses_compaction_model_override_and_sanitizes_encrypted_items()
-> anyhow::Result<()> {
    skip_if_no_network!(Ok(()));
    let server = responses::start_mock_server().await;
    let provider = ModelProviderInfo::create_openai_provider(Some(format!("{}/v1", server.uri())));
    let (session, turn, _events) = make_session_and_context_with_auth_and_config_and_rx(
        CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        Vec::new(),
        move |config| {
            config.model = Some("gpt-5.2".to_string());
            config.model_provider = provider;
            config.model_provider.supports_websockets = false;
            config.compaction.force_local = true;
            config.compaction.model = Some("gpt-5.1-codex-mini".to_string());
            config.compaction.retained_message_token_budget = Some(6_000);
            config.compaction.strip_images = true;
        },
    )
    .await;

    session
        .record_conversation_items(
            &turn,
            turn.model_info(),
            &[
                user_message("Refactor auth module"),
                ResponseItem::Reasoning {
                    id: None,
                    summary: Vec::new(),
                    content: None,
                    encrypted_content: Some("model-specific-encrypted-reasoning".to_string()),
                    internal_chat_message_metadata_passthrough: None,
                },
                ResponseItem::Compaction {
                    id: None,
                    encrypted_content: "model-specific-encrypted-compaction".to_string(),
                    internal_chat_message_metadata_passthrough: None,
                },
            ],
        )
        .await;

    let mock = responses::mount_sse_once(
        &server,
        responses::sse(vec![
            responses::ev_assistant_message("summary", "Cheap model summary."),
            responses::ev_completed("compact-override-resp"),
        ]),
    )
    .await;

    let step = session
        .capture_step_context(turn, &tokio_util::sync::CancellationToken::new())
        .await?;
    let world_state = Arc::new(
        session
            .build_world_state_for_step(&step, /*new_window*/ true)
            .await?,
    );
    run_compact_task(Arc::clone(&session), step, world_state).await?;

    let req = mock.single_request();
    assert_eq!(req.body_json()["model"], json!("gpt-5.1-codex-mini"));
    let body_str = req.body_json().to_string();
    assert!(!body_str.contains("model-specific-encrypted-reasoning"));
    assert!(!body_str.contains("model-specific-encrypted-compaction"));

    let history = session.clone_history().await;
    let joined: String = history
        .raw_items()
        .filter_map(|item| match item {
            ResponseItem::Message { content, .. } => content_items_to_text(content),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("Cheap model summary."));
    Ok(())
}

#[tokio::test]
async fn cold_resume_compaction_triggers_only_when_idle_and_above_min_tokens() {
    let (session, turn, _events) = make_session_and_context_with_auth_and_config_and_rx(
        CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        Vec::new(),
        |config| {
            config.compaction.cold_resume_idle_minutes = Some(15);
            config.compaction.cold_resume_min_tokens = 60_000;
        },
    )
    .await;

    // No prior response recorded -> must not trigger.
    assert!(
        !crate::session::turn::should_run_cold_resume_compaction(&session, &turn, 100_000).await
    );

    // Recent response (5 min ago) -> must not trigger.
    session
        .set_last_response_at(Some(chrono::Utc::now() - chrono::Duration::minutes(5)))
        .await;
    assert!(
        !crate::session::turn::should_run_cold_resume_compaction(&session, &turn, 100_000).await
    );

    // Idle 20 min, below token threshold (30k < 60k) -> must not trigger.
    session
        .set_last_response_at(Some(chrono::Utc::now() - chrono::Duration::minutes(20)))
        .await;
    assert!(
        !crate::session::turn::should_run_cold_resume_compaction(&session, &turn, 30_000).await
    );

    // Idle 20 min, above token threshold (80k >= 60k) -> MUST trigger.
    assert!(
        crate::session::turn::should_run_cold_resume_compaction(&session, &turn, 80_000).await
    );
}

#[tokio::test]
async fn cold_resume_model_override_applies_only_during_cold_resume() -> anyhow::Result<()> {
    skip_if_no_network!(Ok(()));
    let server = responses::start_mock_server().await;
    let provider = ModelProviderInfo::create_openai_provider(Some(format!("{}/v1", server.uri())));
    let (session, turn, _events) = make_session_and_context_with_auth_and_config_and_rx(
        CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        Vec::new(),
        move |config| {
            config.model = Some("gpt-5.2".to_string());
            config.model_provider = provider;
            config.model_provider.supports_websockets = false;
            config.compaction.force_local = true;
            // Warm compaction stays on active model; cold resume offloads to mini.
            config.compaction.model = None;
            config.compaction.cold_resume_model = Some("gpt-5.1-codex-mini".to_string());
        },
    )
    .await;

    session
        .record_conversation_items(&turn, turn.model_info(), &[user_message("Hello")])
        .await;

    let mock = responses::mount_sse_sequence(
        &server,
        vec![
            responses::sse(vec![
                responses::ev_assistant_message("s1", "Warm summary"),
                responses::ev_completed("resp-warm"),
            ]),
            responses::sse(vec![
                responses::ev_assistant_message("s2", "Cold summary"),
                responses::ev_completed("resp-cold"),
            ]),
        ],
    )
    .await;

    // 1. Warm compaction -> active model (gpt-5.2)
    let step_warm = session
        .capture_step_context(Arc::clone(&turn), &tokio_util::sync::CancellationToken::new())
        .await?;
    let ws1 = Arc::new(
        session
            .build_world_state_for_step(&step_warm, /*new_window*/ true)
            .await?,
    );
    run_compact_task(Arc::clone(&session), step_warm, ws1).await?;

    // 2. Cold-resume compaction -> cold_resume_model (gpt-5.1-codex-mini)
    let step_cold = session
        .capture_step_context(turn, &tokio_util::sync::CancellationToken::new())
        .await?;
    step_cold
        .turn
        .extension_data
        .insert(crate::compact_custom::ColdResumeCompaction);
    let ws2 = Arc::new(
        session
            .build_world_state_for_step(&step_cold, /*new_window*/ true)
            .await?,
    );
    run_compact_task(Arc::clone(&session), step_cold, ws2).await?;

    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].body_json()["model"], json!("gpt-5.2"));
    assert_eq!(requests[1].body_json()["model"], json!("gpt-5.1-codex-mini"));
    Ok(())
}

#[tokio::test]
async fn compaction_circuit_breaker_trips_and_resets() {
    let (session, _turn, _events) = make_session_and_context_with_auth_and_config_and_rx(
        CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        Vec::new(),
        |_| {},
    )
    .await;

    assert_eq!(session.compaction_circuit_breaker_tripped(Some(3)).await, None);
    assert_eq!(session.record_compaction_outcome(false).await, 1);
    assert_eq!(session.record_compaction_outcome(false).await, 2);
    assert_eq!(session.compaction_circuit_breaker_tripped(Some(3)).await, None);
    assert_eq!(session.record_compaction_outcome(false).await, 3);
    assert_eq!(
        session.compaction_circuit_breaker_tripped(Some(3)).await,
        Some(3)
    );
    // Effective compaction or manual reset clears the counter.
    assert_eq!(session.record_compaction_outcome(true).await, 0);
    assert_eq!(session.compaction_circuit_breaker_tripped(Some(3)).await, None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_same_model_local_compaction_preserves_cache_prefix_while_stripping_retained_images()
-> anyhow::Result<()> {
    skip_if_no_network!(Ok(()));
    let server = responses::start_mock_server().await;
    let provider = ModelProviderInfo::create_openai_provider(Some(format!("{}/v1", server.uri())));
    let (session, turn, _events) = make_session_and_context_with_auth_and_config_and_rx(
        CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        Vec::new(),
        move |config| {
            config.model = Some("gpt-5.2".to_string());
            config.model_provider = provider;
            config.model_provider.supports_websockets = false;
            config.compaction.force_local = true;
            config.compaction.retained_message_token_budget = Some(6_000);
            config.compaction.strip_images = true;
        },
    )
    .await;

    const TINY_PNG_DATA_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    let image_msg = ResponseItem::Message {
        id: None,
        role: "user".to_string(),
        content: vec![
            ContentItem::InputText {
                text: "Check this screenshot".to_string(),
            },
            ContentItem::InputImage {
                image: ImageReference::Inline {
                    image_url: Arc::from(TINY_PNG_DATA_URL),
                },
                detail: None,
            },
        ],
        phase: None,
        status: None,
        encrypted_content: None,
        internal_chat_message_metadata_passthrough: None,
    };
    session
        .record_conversation_items(&turn, turn.model_info(), &[image_msg.clone()])
        .await;

    let mock = responses::mount_sse_sequence(
        &server,
        vec![
            responses::sse(vec![
                responses::ev_assistant_message("s1", "Warm cached summary"),
                responses::ev_completed("resp-warm-cache"),
            ]),
            responses::sse(vec![
                responses::ev_assistant_message("s2", "Cold text-only summary"),
                responses::ev_completed("resp-cold-cache"),
            ]),
        ],
    )
    .await;

    // 1. Warm same-model compaction: keeps image in request prefix for cache hit,
    //    sets parallel_tool_calls = true, and strips image from post-compaction history.
    let step_warm = session
        .capture_step_context(Arc::clone(&turn), &tokio_util::sync::CancellationToken::new())
        .await?;
    let ws1 = Arc::new(
        session
            .build_world_state_for_step(&step_warm, /*new_window*/ true)
            .await?,
    );
    run_compact_task(Arc::clone(&session), step_warm, ws1).await?;

    let post_warm_history = session.clone_history().await;
    assert!(
        !post_warm_history.raw_items().any(|item| matches!(
            item,
            ResponseItem::Message { content, .. }
                if content.iter().any(|c| matches!(c, ContentItem::InputImage { .. }))
        )),
        "post-compaction retained history must still strip images"
    );

    // 2. Cold-resume compaction: strips image from the compaction input prompt too.
    session
        .record_conversation_items(&turn, turn.model_info(), &[image_msg])
        .await;
    let step_cold = session
        .capture_step_context(turn, &tokio_util::sync::CancellationToken::new())
        .await?;
    step_cold
        .turn
        .extension_data
        .insert(crate::compact_custom::ColdResumeCompaction);
    let ws2 = Arc::new(
        session
            .build_world_state_for_step(&step_cold, /*new_window*/ true)
            .await?,
    );
    run_compact_task(Arc::clone(&session), step_cold, ws2).await?;

    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    let warm_body = requests[0].body_json();
    assert!(
        warm_body.to_string().contains("\"input_image\""),
        "warm same-model compaction must preserve input images so prompt cache prefix matches; got: {warm_body}"
    );
    assert_eq!(warm_body["parallel_tool_calls"], json!(true));
    let cold_body = requests[1].body_json();
    assert!(
        !cold_body.to_string().contains("\"input_image\""),
        "cold-resume compaction should strip input images; got: {cold_body}"
    );
    Ok(())
}
