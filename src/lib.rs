//! pinchy — a small, fast AI coding agent that lives in your terminal.
//!
//! The crate is split into five parts:
//!
//! - [`config`] — user configuration (model, endpoint, enabled tools,
//!   which tools need approval)
//! - [`providers`] — any model provider via JSON, with model capture
//! - [`llm`] — backends: Ollama, OpenAI-compatible, Anthropic
//! - [`agent`] — the tool-use loop that drives a conversation to an answer
//! - [`tools`] — capabilities the agent can call (filesystem, web, shell)
//! - [`mcp`] — the MCP client: tools from external servers, over stdio
//!   or HTTP
//! - [`company`] — the orchestration layer: agents, tasks, budgets,
//!   approvals and the audit log, paperclip-style
//! - [`session`] — conversations saved as JSONL, listed and resumed
//! - [`tui`] — the streaming terminal interface

pub mod agent;
pub mod approvals;
pub mod company;
pub mod config;
pub mod llm;
pub mod mcp;
pub mod providers;
pub mod session;
pub mod tools;
pub mod tui;

pub use config::Config;
