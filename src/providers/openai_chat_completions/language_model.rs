//! Language model implementation for the OpenAI Chat Completions provider.

use crate::core::capabilities::ModelName;
use crate::core::client::LanguageModelClient;
use crate::core::language_model::{
    LanguageModel, LanguageModelOptions, LanguageModelResponse, LanguageModelResponseContentType,
    LanguageModelStreamChunk, LanguageModelStreamChunkType, ProviderStream,
};
use crate::core::messages::AssistantMessage;
use crate::core::tools::{ToolCallInfo, ToolDetails};
use crate::error::Result;
use crate::providers::openai_chat_completions::OpenAIChatCompletions;
use crate::providers::openai_chat_completions::client::{self, types};
use crate::providers::openai_chat_completions::extensions::ToolCallExtraContent;
use async_trait::async_trait;
use futures::StreamExt;

#[derive(Default)]
struct StreamToolCall {
    id: String,
    name: String,
    arguments: String,
    extra_content: Option<serde_json::Value>,
    started: bool,
}

#[derive(Default)]
struct StreamToolCalls {
    by_index: std::collections::BTreeMap<u64, StreamToolCall>,
    current: u64,
}

impl StreamToolCalls {
    fn index_for(&mut self, delta: &types::DeltaToolCall) -> u64 {
        // Explicit indexes are authoritative. Gemini sends a distinct ID
        // per call without an index. Bare argument fragments continue the
        // most recent call, and a repeated ID can resume an earlier one.
        if let Some(index) = delta.index {
            self.current = u64::from(index);
        } else if let Some(id) = delta.id.as_deref().filter(|id| !id.is_empty()) {
            if let Some((&index, _)) = self.by_index.iter().find(|(_, call)| call.id == id) {
                self.current = index;
            } else if let Some((&last, _)) = self.by_index.last_key_value() {
                self.current = last + 1;
            }
        }
        self.current
    }
}

#[async_trait]
impl<M: ModelName> LanguageModel for OpenAIChatCompletions<M> {
    fn name(&self) -> String {
        self.options.model.clone()
    }

    async fn generate_text(
        &mut self,
        options: LanguageModelOptions,
    ) -> Result<LanguageModelResponse> {
        let mut options: client::ChatCompletionsOptions = options.into();
        options.model = self.options.model.clone();
        self.options = options;

        let response: types::ChatCompletionsResponse = self.send(&self.settings.base_url).await?;

        // Convert choices to LanguageModelResponse
        let mut contents = Vec::new();

        for choice in response.choices {
            // Handle reasoning content (for reasoning models like o1, DeepSeek R1)
            if let Some(reasoning) = choice.message.reasoning_content
                && !reasoning.is_empty()
            {
                contents.push(LanguageModelResponseContentType::Reasoning {
                    content: reasoning,
                    extensions: crate::extensions::Extensions::default(),
                });
            }

            // Handle text content. A response's `content` is always a plain
            // string per the API spec (only requests support the array-of-
            // parts shape used for inline images), but `.text()` handles
            // both uniformly since `content` is the same shared type as a
            // request message's.
            let text = choice
                .message
                .content
                .as_ref()
                .map(types::ChatMessageContent::text);
            if let Some(text) = text
                && !text.is_empty()
            {
                contents.push(LanguageModelResponseContentType::Text(text));
            }

            // Handle tool calls
            if let Some(tool_calls) = choice.message.tool_calls {
                for tool_call in tool_calls {
                    let mut tool_info = ToolCallInfo::new(tool_call.function.name);
                    tool_info.id(tool_call.id);
                    tool_info.input(
                        serde_json::from_str(&tool_call.function.arguments)
                            .unwrap_or_else(|_| serde_json::Value::Object(serde_json::Map::new())),
                    );
                    if let Some(extra) = tool_call.extra_content {
                        tool_info.extensions.get_mut::<ToolCallExtraContent>().value = Some(extra);
                    }
                    contents.push(LanguageModelResponseContentType::ToolCall(tool_info));
                }
            }
        }

        Ok(LanguageModelResponse {
            contents,
            usage: response.usage.map(|u| u.into()),
        })
    }

    async fn stream_text(&mut self, options: LanguageModelOptions) -> Result<ProviderStream> {
        let mut options: client::ChatCompletionsOptions = options.into();
        options.model = self.options.model.clone();
        options.stream = Some(true);
        // Note: stream_options is not sent to maintain compatibility with
        // OpenAI-compatible providers that don't support this field (e.g., Z.ai)
        // TODO: There should be a correct way to override options for different
        // open ai compatible providers
        self.options = options;

        let stream = self.send_and_stream(&self.settings.base_url).await?;

        // Emit calls in index order. Gemini signs the first call of a parallel
        // group, so replaying the group in hash order can invalidate the turn.
        let mut calls = StreamToolCalls::default();
        // Track open text / reasoning blocks so we can emit the matching End events
        let mut text_open = false;
        let mut reasoning_open = false;
        // Some providers (OpenAI with `stream_options.include_usage`, agnes, ...)
        // report token usage in a trailing chunk whose choices carry no
        // `finish_reason`. The stream consumer stops reading once a
        // text-completion `Done` is emitted, so that trailing chunk would never
        // be read and its usage silently dropped. Defer the text-completion
        // `Done` until usage arrives (trailing chunk), the stream signals
        // `[DONE]`, or the connection closes — whichever comes first.
        let mut saw_finish = false;
        let mut pending_text_done = false;
        // Same deferral for `finish_reason: "tool_calls"`: the tool-call `Done`
        // messages are stashed here when the finish chunk carried no usage, and
        // flushed once the trailing usage chunk arrives (usage attached to the
        // first message only, so multi-tool steps don't multiply the count) or
        // the stream ends. Without this, every agentic (tool-calling) step from
        // such providers reported zero usage.
        let mut pending_tool_dones: Vec<AssistantMessage> = Vec::new();

        // Map stream events to SDK stream chunks
        let stream = stream.map(move |evt_res| match evt_res {
            Ok(types::ChatCompletionsStreamEvent::Chunk(chunk)) => {
                let mut results = Vec::new();

                for choice in chunk.choices {
                    // Reasoning delta (for reasoning models like o1, DeepSeek R1)
                    if let Some(reasoning) = choice.delta.reasoning_content
                        && !reasoning.is_empty()
                    {
                        if !reasoning_open {
                            reasoning_open = true;
                            results.push(LanguageModelStreamChunk::Delta(
                                LanguageModelStreamChunkType::ReasoningStart,
                            ));
                        }
                        results.push(LanguageModelStreamChunk::Delta(
                            LanguageModelStreamChunkType::ReasoningDelta(reasoning),
                        ));
                    }

                    // Text delta
                    if let Some(content) = choice.delta.content
                        && !content.is_empty()
                    {
                        // Reasoning concluded once text begins
                        if reasoning_open {
                            reasoning_open = false;
                            results.push(LanguageModelStreamChunk::Delta(
                                LanguageModelStreamChunkType::ReasoningEnd,
                            ));
                        }
                        if !text_open {
                            text_open = true;
                            results.push(LanguageModelStreamChunk::Delta(
                                LanguageModelStreamChunkType::TextStart,
                            ));
                        }
                        results.push(LanguageModelStreamChunk::Delta(
                            LanguageModelStreamChunkType::TextDelta(content),
                        ));
                    }

                    // Accumulate tool call deltas
                    if let Some(tool_calls) = choice.delta.tool_calls {
                        for tool_call in tool_calls {
                            let tool_call_index = calls.index_for(&tool_call);
                            let entry = calls.by_index.entry(tool_call_index).or_default();

                            // Accumulate ID
                            if let Some(id) = tool_call.id.filter(|id| !id.is_empty()) {
                                entry.id = id;
                            }

                            // Preserve provider-specific extra_content (e.g. Gemini thought_signature)
                            if let Some(extra) = tool_call.extra_content {
                                entry.extra_content = Some(extra);
                            }

                            // Accumulate name and arguments
                            if let Some(function) = tool_call.function {
                                if let Some(name) = function.name
                                    && !name.is_empty()
                                {
                                    entry.name = name;
                                }

                                // Emit ToolCallStart once we have both id and name
                                if !entry.started && !entry.name.is_empty() {
                                    entry.started = true;
                                    let tool_id = if entry.id.is_empty() {
                                        format!("openai-tool-call-{tool_call_index}")
                                    } else {
                                        entry.id.clone()
                                    };
                                    results.push(LanguageModelStreamChunk::Delta(
                                        LanguageModelStreamChunkType::ToolCallStart(ToolDetails {
                                            id: tool_id,
                                            name: entry.name.clone(),
                                        }),
                                    ));
                                }

                                if let Some(args) = function.arguments {
                                    entry.arguments.push_str(&args);
                                    let tool_call_id = if entry.id.is_empty() {
                                        format!("openai-tool-call-{tool_call_index}")
                                    } else {
                                        entry.id.clone()
                                    };
                                    results.push(LanguageModelStreamChunk::Delta(
                                        LanguageModelStreamChunkType::ToolCallDelta {
                                            id: tool_call_id,
                                            delta: args,
                                        },
                                    ));
                                }
                            }
                        }
                    }

                    if let Some(finish_reason) = choice.finish_reason {
                        saw_finish = true;
                        let usage = chunk.usage.clone().map(|u| u.into());

                        // Gemini's OpenAI endpoint ends a tool turn with "stop".
                        // A normal text stop still takes the original path.
                        match finish_reason.as_str() {
                            "stop" if calls.by_index.is_empty() => {
                                if reasoning_open {
                                    reasoning_open = false;
                                    results.push(LanguageModelStreamChunk::Delta(
                                        LanguageModelStreamChunkType::ReasoningEnd,
                                    ));
                                }
                                if text_open {
                                    text_open = false;
                                    results.push(LanguageModelStreamChunk::Delta(
                                        LanguageModelStreamChunkType::TextEnd,
                                    ));
                                }
                                // Emit `Done` now only when usage is already
                                // present in this chunk; otherwise defer until a
                                // trailing usage chunk (or stream end) so the
                                // token usage isn't dropped.
                                match usage {
                                    Some(u) => {
                                        results.push(LanguageModelStreamChunk::Done(
                                            AssistantMessage {
                                                content: LanguageModelResponseContentType::Text(
                                                    String::new(),
                                                ),
                                                usage: Some(u),
                                            },
                                        ));
                                    }
                                    None => pending_text_done = true,
                                }
                            }
                            "length" => {
                                if reasoning_open {
                                    reasoning_open = false;
                                    results.push(LanguageModelStreamChunk::Delta(
                                        LanguageModelStreamChunkType::ReasoningEnd,
                                    ));
                                }
                                if text_open {
                                    text_open = false;
                                    results.push(LanguageModelStreamChunk::Delta(
                                        LanguageModelStreamChunkType::TextEnd,
                                    ));
                                }
                                results.push(LanguageModelStreamChunk::Delta(
                                    LanguageModelStreamChunkType::Incomplete(
                                        "max_tokens".to_string(),
                                    ),
                                ));
                                match usage {
                                    Some(u) => {
                                        results.push(LanguageModelStreamChunk::Done(
                                            AssistantMessage {
                                                content: LanguageModelResponseContentType::Text(
                                                    String::new(),
                                                ),
                                                usage: Some(u),
                                            },
                                        ));
                                    }
                                    None => pending_text_done = true,
                                }
                            }
                            "tool_calls" | "function_call" | "stop" => {
                                // Build the accumulated tool-call `Done`s. When
                                // this finish chunk carries no usage, defer them
                                // (like the text path above) until the trailing
                                // usage chunk or stream end, so providers that
                                // report usage in a separate final chunk don't
                                // yield zero-usage tool steps.
                                if calls.by_index.is_empty() {
                                    return Err(crate::error::Error::Other(
                                        "Tool finish_reason without any tool calls".into(),
                                    ));
                                }
                                let mut dones = Vec::new();
                                for (index, call) in std::mem::take(&mut calls).by_index {
                                    let StreamToolCall {
                                        id,
                                        name,
                                        arguments: args,
                                        extra_content,
                                        ..
                                    } = call;
                                    let resolved_id = if id.is_empty() {
                                        format!("openai-tool-call-{index}")
                                    } else {
                                        id
                                    };
                                    // Do not turn a truncated call into a real
                                    // invocation with default arguments.
                                    if name.is_empty() {
                                        return Err(crate::error::Error::ToolCallError(
                                            "Streamed tool call has no name".into(),
                                        ));
                                    }
                                    let input = if args.is_empty() {
                                        serde_json::json!({})
                                    } else {
                                        serde_json::from_str(&args).map_err(|err| {
                                            crate::error::Error::ToolCallError(format!(
                                                "Invalid streamed tool arguments: {err}"
                                            ))
                                        })?
                                    };
                                    let mut tool_info = ToolCallInfo::new(name);
                                    tool_info.id(resolved_id);
                                    tool_info.input(input);
                                    if let Some(extra) = extra_content {
                                        tool_info
                                            .extensions
                                            .get_mut::<ToolCallExtraContent>()
                                            .value = Some(extra);
                                    }
                                    dones.push(AssistantMessage {
                                        content: LanguageModelResponseContentType::ToolCall(
                                            tool_info,
                                        ),
                                        // Attach usage to the first call only, so
                                        // a multi-tool step isn't counted once
                                        // per call by step-usage summation.
                                        usage: if dones.is_empty() {
                                            usage.clone()
                                        } else {
                                            None
                                        },
                                    });
                                }
                                if usage.is_some() {
                                    results.extend(
                                        dones.into_iter().map(LanguageModelStreamChunk::Done),
                                    );
                                } else {
                                    pending_tool_dones = dones;
                                }
                            }
                            "content_filter" => {
                                results.push(LanguageModelStreamChunk::Done(AssistantMessage {
                                    content: LanguageModelResponseContentType::Text(String::new()),
                                    usage,
                                }));
                                results.push(LanguageModelStreamChunk::Delta(
                                    LanguageModelStreamChunkType::failed("Content filtered"),
                                ));
                            }
                            // For any unknown finish reason emit NotSupported then close cleanly
                            other => {
                                results.push(LanguageModelStreamChunk::Delta(
                                    LanguageModelStreamChunkType::NotSupported(format!(
                                        "Unknown finish_reason: {other}"
                                    )),
                                ));
                                results.push(LanguageModelStreamChunk::Done(AssistantMessage {
                                    content: LanguageModelResponseContentType::Text(String::new()),
                                    usage,
                                }));
                            }
                        }
                    }
                }

                // Trailing usage chunk: the provider reported `finish_reason` in
                // an earlier chunk (deferred above) and carries token usage here,
                // in a chunk whose choices have no `finish_reason`. Flush the
                // deferred `Done`(s) now so the usage is recorded.
                if let Some(u) = chunk.usage.clone() {
                    if pending_text_done {
                        pending_text_done = false;
                        results.push(LanguageModelStreamChunk::Done(AssistantMessage {
                            content: LanguageModelResponseContentType::Text(String::new()),
                            usage: Some(u.into()),
                        }));
                    } else if !pending_tool_dones.is_empty() {
                        let mut dones = std::mem::take(&mut pending_tool_dones);
                        if let Some(first) = dones.first_mut() {
                            first.usage = Some(u.into());
                        }
                        results.extend(dones.into_iter().map(LanguageModelStreamChunk::Done));
                    }
                }

                Ok(results)
            }
            Ok(types::ChatCompletionsStreamEvent::Open) => Ok(vec![]),
            Ok(types::ChatCompletionsStreamEvent::Done) => {
                // Without a terminal event the request loop assumes another
                // model step is needed and can resend this prompt indefinitely.
                if !saw_finish {
                    return Err(crate::error::Error::Other(
                        "Chat stream ended without a finish_reason".into(),
                    ));
                }
                // Stream signalled `[DONE]`. If a `Done` (text or tool-call) was
                // deferred and no trailing usage chunk ever arrived, flush it now
                // (without usage) so the assistant message is still recorded.
                if pending_text_done {
                    pending_text_done = false;
                    Ok(vec![LanguageModelStreamChunk::Done(AssistantMessage {
                        content: LanguageModelResponseContentType::Text(String::new()),
                        usage: None,
                    })])
                } else if !pending_tool_dones.is_empty() {
                    Ok(std::mem::take(&mut pending_tool_dones)
                        .into_iter()
                        .map(LanguageModelStreamChunk::Done)
                        .collect())
                } else {
                    Ok(vec![])
                }
            }
            Ok(types::ChatCompletionsStreamEvent::Error(e)) => {
                Ok(vec![LanguageModelStreamChunk::Delta(
                    LanguageModelStreamChunkType::failed(e),
                )])
            }
            Err(e) => {
                // A finished response whose stream closes without an explicit
                // `[DONE]` surfaces here as a stream-end error. If we deferred a
                // `Done` (text or tool-call), treat this as normal termination
                // and flush it rather than failing the turn.
                if pending_text_done {
                    pending_text_done = false;
                    Ok(vec![LanguageModelStreamChunk::Done(AssistantMessage {
                        content: LanguageModelResponseContentType::Text(String::new()),
                        usage: None,
                    })])
                } else if !pending_tool_dones.is_empty() {
                    Ok(std::mem::take(&mut pending_tool_dones)
                        .into_iter()
                        .map(LanguageModelStreamChunk::Done)
                        .collect())
                } else {
                    Err(e)
                }
            }
        });

        Ok(Box::pin(stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::language_model::{LanguageModelOptions, ReasoningEffort};
    use crate::core::tools::{Tool, ToolExecute, ToolList};
    use crate::core::{DynamicModel, LanguageModelRequest, Message};
    use futures::StreamExt;
    use schemars::{JsonSchema, schema_for};
    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use std::collections::HashMap;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[derive(Debug, Serialize, Deserialize, JsonSchema)]
    struct StructuredOutput {
        answer: String,
    }

    #[derive(Debug, Serialize, Deserialize, JsonSchema)]
    struct SumInput {
        a: i32,
        b: i32,
    }

    fn test_model(base_url: String) -> OpenAIChatCompletions<DynamicModel> {
        let mut model = OpenAIChatCompletions::<DynamicModel>::model_name("gpt-4o-mini");
        model.settings.base_url = base_url;
        model.settings.api_key = "test-key".to_string();
        model
    }

    fn chat_completion_response(content: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "name": null,
                        "tool_calls": null,
                        "tool_call_id": null
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2
            }
        }))
    }

    fn content_length(request: &str) -> usize {
        request
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length").then(|| {
                    value
                        .trim()
                        .parse::<usize>()
                        .expect("content-length should parse")
                })
            })
            .unwrap_or_default()
    }

    fn header_value<'a>(request: &'a str, name: &str) -> Option<&'a str> {
        request.lines().find_map(|line| {
            let (header_name, value) = line.split_once(':')?;
            header_name
                .eq_ignore_ascii_case(name)
                .then_some(value.trim())
        })
    }

    fn body_json(request: &str) -> serde_json::Value {
        let (_, body) = request
            .split_once("\r\n\r\n")
            .expect("request should contain headers and body");

        serde_json::from_str(body).expect("request body should be valid json")
    }

    fn sum_tool() -> Tool {
        Tool::builder()
            .name("sum")
            .description("Adds two numbers")
            .input_schema(schema_for!(SumInput))
            .execute(ToolExecute::from_sync(|_, _| Ok("3".to_string())))
            .build()
            .expect("tool should build")
    }

    async fn spawn_sse_server() -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener should bind");
        let address = listener.local_addr().expect("listener should have address");

        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("server should accept");
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 1024];

            loop {
                let read = socket
                    .read(&mut chunk)
                    .await
                    .expect("request should be readable");
                if read == 0 {
                    break;
                }

                buffer.extend_from_slice(&chunk[..read]);

                if let Some(headers_end) =
                    buffer.windows(4).position(|window| window == b"\r\n\r\n")
                {
                    let headers_end = headers_end + 4;
                    let request = String::from_utf8_lossy(&buffer).to_string();
                    let body_length = content_length(&request);
                    if buffer.len() >= headers_end + body_length {
                        break;
                    }
                }
            }

            let request = String::from_utf8(buffer).expect("request should be valid utf-8");
            let response_body = concat!(
                "data: {",
                "\"id\":\"chatcmpl-1\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{\"content\":\"Hello\"},",
                "\"finish_reason\":null",
                "}]",
                "}\n\n",
                "data: {",
                "\"id\":\"chatcmpl-1\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{},",
                "\"finish_reason\":\"stop\"",
                "}]",
                "}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );

            socket
                .write_all(response.as_bytes())
                .await
                .expect("response should be writable");

            request
        });

        (format!("http://{}", address), handle)
    }

    /// Reserves a `127.0.0.1` port and immediately releases it (so an
    /// early connection attempt against it is refused), then spawns a task
    /// that waits `delay` before binding a one-shot SSE server on that exact
    /// port. Used to exercise `send_and_stream`'s connect-retry: the first
    /// attempt hits "connection refused" (a retryable transport error) and
    /// the retry succeeds once the delayed listener comes up.
    async fn spawn_delayed_sse_server(delay: Duration) -> String {
        let reserved = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener should bind");
        let address = reserved.local_addr().expect("listener should have address");
        drop(reserved); // free the port so the first connect attempt is refused

        tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            let listener = TcpListener::bind(address)
                .await
                .expect("delayed listener should rebind the same port");
            let (mut socket, _) = listener.accept().await.expect("server should accept");

            let mut buffer = Vec::new();
            let mut chunk = [0u8; 1024];
            loop {
                let read = socket
                    .read(&mut chunk)
                    .await
                    .expect("request should be readable");
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&chunk[..read]);
                if let Some(headers_end) =
                    buffer.windows(4).position(|window| window == b"\r\n\r\n")
                {
                    let headers_end = headers_end + 4;
                    let request = String::from_utf8_lossy(&buffer).to_string();
                    let body_length = content_length(&request);
                    if buffer.len() >= headers_end + body_length {
                        break;
                    }
                }
            }

            let response_body = concat!(
                "data: {",
                "\"id\":\"chatcmpl-1\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{\"content\":\"Hello\"},",
                "\"finish_reason\":null",
                "}]",
                "}\n\n",
                "data: {",
                "\"id\":\"chatcmpl-1\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{},",
                "\"finish_reason\":\"stop\"",
                "}]",
                "}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            socket
                .write_all(response.as_bytes())
                .await
                .expect("response should be writable");
        });

        format!("http://{}", address)
    }

    #[tokio::test]
    async fn test_stream_text_retries_connection_refused_and_succeeds() {
        // Nothing is listening on the reserved port for the first ~200ms, so
        // the initial connection attempt fails with a retryable transport
        // error ("connection refused"). `send_and_stream`'s connect-retry
        // (500ms initial backoff) should transparently retry once the
        // delayed server comes up, and the stream should still yield the
        // full response with no visible error to the caller.
        let base_url = spawn_delayed_sse_server(Duration::from_millis(200)).await;

        let mut model = test_model(base_url);
        let mut stream = model
            .stream_text(LanguageModelOptions {
                messages: vec![Message::User("Hello".to_string().into()).into()],
                ..Default::default()
            })
            .await
            .expect("stream should eventually connect after the transient failure");

        let mut chunks = Vec::new();
        while let Ok(Some(item)) = tokio::time::timeout(Duration::from_secs(2), stream.next()).await
        {
            chunks.extend(item.expect("stream event should parse"));
        }

        let text: String = chunks
            .iter()
            .filter_map(|c| match c {
                LanguageModelStreamChunk::Delta(LanguageModelStreamChunkType::TextDelta(t)) => {
                    Some(t.clone())
                }
                _ => None,
            })
            .collect();

        assert_eq!(text, "Hello");
    }

    #[tokio::test]
    async fn test_generate_text_sends_request_body_without_custom_headers() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer test-key"))
            .and(header("content-type", "application/json"))
            .and(body_partial_json(json!({
                "model": "gpt-4o-mini",
                "messages": [
                    { "role": "system", "content": "You are helpful" },
                    { "role": "user", "content": "Hello" }
                ],
                "seed": 42,
                "temperature": 0.7,
                "top_p": 0.8,
                "max_completion_tokens": 256,
                "stop": "END",
                "presence_penalty": 0.2,
                "frequency_penalty": 0.5,
                "reasoning_effort": "high",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "StructuredOutput",
                        "strict": true,
                        "schema": {
                            "additionalProperties": false,
                            "properties": {
                                "answer": {}
                            }
                        }
                    }
                },
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "sum",
                        "description": "Adds two numbers",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "a": {},
                                "b": {}
                            }
                        }
                    }
                }],
                "tool_choice": "auto",
                "parallel_tool_calls": true
            })))
            .respond_with(chat_completion_response("ok"))
            .expect(1)
            .mount(&server)
            .await;

        let mut request = LanguageModelRequest::builder()
            .model(test_model(server.uri()))
            .messages(vec![Message::User("Hello".to_string().into())])
            .seed(42u32)
            .temperature(70u32)
            .top_p(80u32)
            .stop_sequences(vec!["END".to_string()])
            .frequency_penalty(0.5_f32)
            .build();
        request.system = Some("You are helpful".to_string());
        request.schema = Some(schema_for!(StructuredOutput));
        request.tools = Some(ToolList::new(vec![sum_tool()]));
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.max_output_tokens = Some(256);
        request.presence_penalty = Some(0.2);

        let response = request
            .generate_text()
            .await
            .expect("request should succeed");

        assert_eq!(response.text().as_deref(), Some("ok"));
    }

    #[tokio::test]
    async fn test_generate_text_merges_custom_headers_into_request() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer test-key"))
            .and(header("x-trace-id", "trace-123"))
            .and(body_partial_json(json!({
                "model": "gpt-4o-mini",
                "messages": [
                    { "role": "user", "content": "Hello" }
                ],
                "seed": 42,
                "frequency_penalty": 0.5
            })))
            .respond_with(chat_completion_response("ok"))
            .expect(1)
            .mount(&server)
            .await;

        let response = LanguageModelRequest::builder()
            .model(test_model(server.uri()))
            .messages(vec![Message::User("Hello".to_string().into())])
            .seed(42u32)
            .frequency_penalty(0.5_f32)
            .headers(HashMap::from([(
                "x-trace-id".to_string(),
                "trace-123".to_string(),
            )]))
            .build()
            .generate_text()
            .await
            .expect("request should succeed");

        assert_eq!(response.text().as_deref(), Some("ok"));
    }

    #[tokio::test]
    async fn test_generate_text_merges_provider_and_request_body_overrides() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_partial_json(json!({
                "model": "gpt-4o-mini",
                "messages": [
                    { "role": "user", "content": "Hello" }
                ],
                "temperature": 0.9,
                "service_tier": "flex"
            })))
            .respond_with(chat_completion_response("ok"))
            .expect(1)
            .mount(&server)
            .await;

        let mut model = test_model(server.uri());
        model.settings.body = Some(
            json!({
                "service_tier": "flex"
            })
            .as_object()
            .expect("provider body should be an object")
            .clone(),
        );

        let response = LanguageModelRequest::builder()
            .model(model)
            .messages(vec![Message::User("Hello".to_string().into())])
            .temperature(60u32)
            .body(json!({
                "temperature": 0.9
            }))
            .build()
            .generate_text()
            .await
            .expect("request should succeed");

        assert_eq!(response.text().as_deref(), Some("ok"));
    }

    #[tokio::test]
    async fn test_stream_text_sends_streaming_request_without_custom_headers() {
        let (base_url, request_handle) = spawn_sse_server().await;

        let mut model = test_model(base_url);
        let mut stream = model
            .stream_text(LanguageModelOptions {
                system: Some("You are helpful".to_string()),
                messages: vec![Message::User("Hello".to_string().into()).into()],
                schema: Some(schema_for!(StructuredOutput)),
                seed: Some(42),
                temperature: Some(70),
                top_p: Some(80),
                max_output_tokens: Some(256),
                stop_sequences: Some(vec!["END".to_string()]),
                presence_penalty: Some(0.2),
                frequency_penalty: Some(0.5),
                reasoning_effort: Some(ReasoningEffort::High),
                tools: Some(ToolList::new(vec![sum_tool()])),
                ..Default::default()
            })
            .await
            .expect("stream request should succeed");

        // Consume a chunk to ensure the request has been fully received by the mock server
        // before we inspect the captured request.
        let first_item = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("stream should yield an event")
            .expect("stream should not end immediately")
            .expect("stream event should parse");

        assert!(!first_item.is_empty());

        let request = request_handle
            .await
            .expect("request capture should succeed");
        assert!(request.starts_with("POST /chat/completions HTTP/1.1"));
        assert_eq!(
            header_value(&request, "authorization"),
            Some("Bearer test-key")
        );
        assert_eq!(
            header_value(&request, "content-type"),
            Some("application/json")
        );

        let body = body_json(&request);
        assert_eq!(body["model"], json!("gpt-4o-mini"));
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["seed"], json!(42));
        assert_eq!(body["temperature"], json!(0.7));
        assert_eq!(body["top_p"], json!(0.8));
        assert_eq!(body["max_completion_tokens"], json!(256));
        assert_eq!(body["stop"], json!("END"));
        assert_eq!(body["presence_penalty"], json!(0.2));
        assert_eq!(body["frequency_penalty"], json!(0.5));
        assert_eq!(body["reasoning_effort"], json!("high"));

        let messages = body["messages"]
            .as_array()
            .expect("messages should be an array");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], json!("system"));
        assert_eq!(messages[0]["content"], json!("You are helpful"));
        assert_eq!(messages[1]["role"], json!("user"));
        assert_eq!(messages[1]["content"], json!("Hello"));

        assert_eq!(body["response_format"]["type"], json!("json_schema"));
        assert_eq!(
            body["response_format"]["json_schema"]["name"],
            json!("StructuredOutput")
        );
        assert_eq!(
            body["response_format"]["json_schema"]["strict"],
            json!(true)
        );
        assert_eq!(
            body["response_format"]["json_schema"]["schema"]["additionalProperties"],
            json!(false)
        );
        assert!(
            body["response_format"]["json_schema"]["schema"]["properties"]
                .get("answer")
                .is_some()
        );

        let tools = body["tools"].as_array().expect("tools should be an array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], json!("function"));
        assert_eq!(tools[0]["function"]["name"], json!("sum"));
        assert_eq!(
            tools[0]["function"]["description"],
            json!("Adds two numbers")
        );
        assert_eq!(tools[0]["function"]["strict"], json!(true));
        assert_eq!(tools[0]["function"]["parameters"]["type"], json!("object"));
        assert_eq!(
            tools[0]["function"]["parameters"]["additionalProperties"],
            json!(false)
        );
        assert!(
            tools[0]["function"]["parameters"]["properties"]
                .get("a")
                .is_some()
        );
        assert!(
            tools[0]["function"]["parameters"]["properties"]
                .get("b")
                .is_some()
        );
        assert_eq!(body["tool_choice"], json!("auto"));
        assert_eq!(body["parallel_tool_calls"], json!(true));
    }

    #[tokio::test]
    async fn test_stream_text_merges_custom_headers_into_request() {
        let (base_url, request_handle) = spawn_sse_server().await;

        let mut model = test_model(base_url);
        let mut stream = model
            .stream_text(LanguageModelOptions {
                messages: vec![Message::User("Hello".to_string().into()).into()],
                headers: Some(HashMap::from([(
                    "x-trace-id".to_string(),
                    "stream-123".to_string(),
                )])),
                temperature: Some(60),
                top_p: Some(95),
                ..Default::default()
            })
            .await
            .expect("stream request should succeed");

        // Consume a chunk to ensure the request has been fully received by the mock server
        // before we inspect the captured request.
        let first_item = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("stream should yield an event")
            .expect("stream should not end immediately")
            .expect("stream event should parse");

        assert!(!first_item.is_empty());

        let request = request_handle
            .await
            .expect("request capture should succeed");
        assert!(request.starts_with("POST /chat/completions HTTP/1.1"));
        assert_eq!(
            header_value(&request, "authorization"),
            Some("Bearer test-key")
        );
        assert_eq!(header_value(&request, "x-trace-id"), Some("stream-123"));
        assert!(request.contains("\"stream\":true"));
        assert!(request.contains("\"temperature\":0.6"));
        assert!(request.contains("\"top_p\":0.95"));
    }

    // Emulates providers (OpenAI with `stream_options.include_usage`, agnes)
    // that report token usage in a trailing chunk: the `stop` chunk carries no
    // usage, and a later choice-less chunk holds the usage before `[DONE]`.
    async fn spawn_sse_server_trailing_usage() -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener should bind");
        let address = listener.local_addr().expect("listener should have address");

        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("server should accept");
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 1024];

            loop {
                let read = socket
                    .read(&mut chunk)
                    .await
                    .expect("request should be readable");
                if read == 0 {
                    break;
                }

                buffer.extend_from_slice(&chunk[..read]);

                if let Some(headers_end) =
                    buffer.windows(4).position(|window| window == b"\r\n\r\n")
                {
                    let headers_end = headers_end + 4;
                    let request = String::from_utf8_lossy(&buffer).to_string();
                    let body_length = content_length(&request);
                    if buffer.len() >= headers_end + body_length {
                        break;
                    }
                }
            }

            let request = String::from_utf8(buffer).expect("request should be valid utf-8");
            let response_body = concat!(
                "data: {",
                "\"id\":\"chatcmpl-1\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{\"content\":\"Hello\"},",
                "\"finish_reason\":null",
                "}]",
                "}\n\n",
                "data: {",
                "\"id\":\"chatcmpl-1\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{},",
                "\"finish_reason\":\"stop\"",
                "}]",
                "}\n\n",
                "data: {",
                "\"id\":\"chatcmpl-1\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[],",
                "\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7,\"total_tokens\":18}",
                "}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );

            socket
                .write_all(response.as_bytes())
                .await
                .expect("response should be writable");

            request
        });

        (format!("http://{}", address), handle)
    }

    #[tokio::test]
    async fn test_stream_text_captures_trailing_usage_chunk() {
        let (base_url, request_handle) = spawn_sse_server_trailing_usage().await;

        let mut model = test_model(base_url);
        let mut stream = model
            .stream_text(LanguageModelOptions {
                messages: vec![Message::User("Hello".to_string().into()).into()],
                ..Default::default()
            })
            .await
            .expect("stream request should succeed");

        let mut chunks = Vec::new();
        while let Ok(Some(item)) = tokio::time::timeout(Duration::from_secs(1), stream.next()).await
        {
            chunks.extend(item.expect("stream event should parse"));
        }

        let _ = request_handle
            .await
            .expect("request capture should succeed");

        let usage = chunks
            .iter()
            .find_map(|chunk| match chunk {
                LanguageModelStreamChunk::Done(message) => Some(message.usage.clone()),
                _ => None,
            })
            .expect("stream should emit a Done chunk")
            .expect("Done chunk should carry usage from the trailing chunk");

        assert_eq!(usage.input_tokens, Some(11));
        assert_eq!(usage.output_tokens, Some(7));
    }

    // Same trailing-usage pattern but for a tool-call step: the
    // `finish_reason: "tool_calls"` chunk carries no usage; a later
    // choice-less chunk holds it (agnes and OpenAI with
    // `stream_options.include_usage` both do this). The tool-call `Done`
    // must be deferred and flushed with that usage attached.
    async fn spawn_sse_server_tool_call_trailing_usage() -> (String, tokio::task::JoinHandle<String>)
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener should bind");
        let address = listener.local_addr().expect("listener should have address");

        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("server should accept");
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 1024];

            loop {
                let read = socket
                    .read(&mut chunk)
                    .await
                    .expect("request should be readable");
                if read == 0 {
                    break;
                }

                buffer.extend_from_slice(&chunk[..read]);

                if let Some(headers_end) =
                    buffer.windows(4).position(|window| window == b"\r\n\r\n")
                {
                    let headers_end = headers_end + 4;
                    let request = String::from_utf8_lossy(&buffer).to_string();
                    let body_length = content_length(&request);
                    if buffer.len() >= headers_end + body_length {
                        break;
                    }
                }
            }

            let request = String::from_utf8(buffer).expect("request should be valid utf-8");
            let response_body = concat!(
                "data: {",
                "\"id\":\"chatcmpl-2\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"type\":\"function\",",
                "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}]},",
                "\"finish_reason\":null",
                "}]",
                "}\n\n",
                "data: {",
                "\"id\":\"chatcmpl-2\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[{",
                "\"index\":0,",
                "\"delta\":{},",
                "\"finish_reason\":\"tool_calls\"",
                "}]",
                "}\n\n",
                "data: {",
                "\"id\":\"chatcmpl-2\",",
                "\"object\":\"chat.completion.chunk\",",
                "\"created\":0,",
                "\"model\":\"gpt-4o-mini\",",
                "\"choices\":[],",
                "\"usage\":{\"prompt_tokens\":555,\"completion_tokens\":63,\"total_tokens\":618}",
                "}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );

            socket
                .write_all(response.as_bytes())
                .await
                .expect("response should be writable");

            request
        });

        (format!("http://{}", address), handle)
    }

    #[tokio::test]
    async fn test_stream_tool_call_captures_trailing_usage_chunk() {
        let (base_url, request_handle) = spawn_sse_server_tool_call_trailing_usage().await;

        let mut model = test_model(base_url);
        let mut stream = model
            .stream_text(LanguageModelOptions {
                messages: vec![Message::User("Weather in Paris?".to_string().into()).into()],
                ..Default::default()
            })
            .await
            .expect("stream request should succeed");

        let mut chunks = Vec::new();
        while let Ok(Some(item)) = tokio::time::timeout(Duration::from_secs(1), stream.next()).await
        {
            chunks.extend(item.expect("stream event should parse"));
        }

        let _ = request_handle
            .await
            .expect("request capture should succeed");

        let done = chunks
            .iter()
            .find_map(|chunk| match chunk {
                LanguageModelStreamChunk::Done(message) => Some(message.clone()),
                _ => None,
            })
            .expect("stream should emit a tool-call Done chunk");

        assert!(
            matches!(
                &done.content,
                LanguageModelResponseContentType::ToolCall(info) if info.tool.name == "get_weather"
            ),
            "Done must carry the tool call, got: {:?}",
            done.content
        );
        let usage = done
            .usage
            .expect("tool-call Done must carry usage from the trailing chunk");
        assert_eq!(usage.input_tokens, Some(555));
        assert_eq!(usage.output_tokens, Some(63));
    }

    async fn mock_tool_stream(deltas: Vec<serde_json::Value>, finish: Option<&str>) -> MockServer {
        let server = MockServer::start().await;
        let mut body = String::new();
        for delta in deltas {
            let chunk = json!({
                "id":"turn", "object":"chat.completion.chunk","model":"test","created":0,
                "choices":[{"delta":{"tool_calls":[delta]}}]
            });
            body.push_str(&format!("data: {chunk}\n\n"));
        }
        if let Some(reason) = finish {
            let chunk = json!({
                "id":"turn","object":"chat.completion.chunk","model":"test","created":0,
                "choices":[{"delta":{},"finish_reason":reason}],
                "usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}
            });
            body.push_str(&format!("data: {chunk}\n\n"));
        }
        body.push_str("data: [DONE]\n\n");
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn stop_hook_sees_the_entire_gemini_tool_batch() {
        let signature = json!({"google":{"thought_signature":"signed"}});
        let server = mock_tool_stream(vec![
            json!({"id":"first","function":{"name":"sum","arguments":"{\"a\":1,"},"extra_content":signature}),
            json!({"id":"second","function":{"name":"sum","arguments":"{\"a\":3,"}}),
            json!({"function":{"arguments":"\"b\":4}"}}),
            json!({"id":"first","function":{"arguments":"\"b\":2}"}}),
        ],Some("stop")).await;
        let mut request = LanguageModelRequest::builder()
            .model(test_model(server.uri()))
            .prompt("Add both pairs")
            .stop_when(|_| true)
            .build();
        request.tools = Some(ToolList::new(vec![sum_tool()]));
        let mut response = request.stream_text().await.unwrap();
        let mut calls = Vec::new();
        let mut results = Vec::new();
        while let Some(chunk) = response.stream.next().await {
            match chunk {
                LanguageModelStreamChunkType::ToolCallAvailable(info) => calls.push(info),
                LanguageModelStreamChunkType::ToolCallEnd(info) => results.push(info.tool.id),
                LanguageModelStreamChunkType::Failed { message, .. } => panic!("{message}"),
                _ => {}
            }
        }
        assert_eq!(results, ["first", "second"]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].input, json!({"a":1,"b":2}));
        assert_eq!(calls[1].input, json!({"a":3,"b":4}));
        assert_eq!(
            calls[0]
                .extensions
                .get::<ToolCallExtraContent>()
                .value
                .as_ref(),
            Some(&signature)
        );
        assert!(
            calls[1]
                .extensions
                .get::<ToolCallExtraContent>()
                .value
                .is_none()
        );
        assert_eq!(response.usage().await.input_tokens, Some(11));
    }

    #[tokio::test]
    async fn explicit_indices_restore_call_order_and_join_argument_fragments() {
        let server = mock_tool_stream(vec![
            json!({"index":1,"id":"second","function":{"name":"sum","arguments":"{\"a\":3,"}}),
            json!({"index":0,"id":"first","function":{"name":"sum","arguments":"{\"a\":1,\"b\":2}"}}),
            json!({"index":1,"function":{"arguments":"\"b\":4}"}}),
        ],Some("tool_calls")).await;
        let mut model = test_model(server.uri());
        let mut stream = model
            .stream_text(LanguageModelOptions::default())
            .await
            .unwrap();
        let mut calls = Vec::new();
        while let Some(chunk) = stream.next().await {
            for part in chunk.unwrap() {
                if let LanguageModelStreamChunk::Done(AssistantMessage {
                    content: LanguageModelResponseContentType::ToolCall(info),
                    ..
                }) = part
                {
                    calls.push(info);
                }
            }
        }
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool.id, "first");
        assert_eq!(calls[1].tool.id, "second");
        assert_eq!(calls[1].input, json!({"a":3,"b":4}));
    }

    #[tokio::test]
    async fn done_without_finish_does_not_request_another_step() {
        let server = mock_tool_stream(vec![], None).await;
        let mut response = LanguageModelRequest::builder()
            .model(test_model(server.uri()))
            .prompt("test")
            .build()
            .stream_text()
            .await
            .unwrap();
        let chunk = tokio::time::timeout(Duration::from_secs(3), response.stream.next())
            .await
            .unwrap();
        assert!(
            matches!(chunk, Some(LanguageModelStreamChunkType::Failed{message,..}) if message.contains("finish_reason"))
        );
        assert!(response.stream.next().await.is_none());
    }

    #[tokio::test]
    async fn stop_with_truncated_arguments_never_runs_a_tool() {
        let server = mock_tool_stream(
            vec![json!({"id":"call","function":{"name":"sum","arguments":"{"}})],
            Some("stop"),
        )
        .await;
        let mut request = LanguageModelRequest::builder()
            .model(test_model(server.uri()))
            .prompt("test")
            .stop_when(|_| true)
            .build();
        request.tools = Some(ToolList::new(vec![sum_tool()]));
        let mut response = request.stream_text().await.unwrap();
        let mut failed = false;
        while let Some(chunk) = response.stream.next().await {
            match chunk {
                LanguageModelStreamChunkType::Failed { .. } => failed = true,
                LanguageModelStreamChunkType::ToolCallAvailable(_)
                | LanguageModelStreamChunkType::ToolCallEnd(_) => panic!("ran a partial call"),
                _ => {}
            }
        }
        assert!(failed);
    }
}
