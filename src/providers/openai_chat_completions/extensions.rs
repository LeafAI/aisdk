//! OpenAI Chat Completions tool-call extension metadata.

/// Opaque `extra_content` attached to a tool call by OpenAI-compatible backends
/// (for example Gemini's `extra_content.google.thought_signature`).
///
/// Preserved on `ToolCallInfo::extensions` and echoed back verbatim when the
/// assistant tool call is serialized on subsequent turns.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCallExtraContent {
    /// Raw JSON value of the `extra_content` field, if present.
    pub value: Option<serde_json::Value>,
}
