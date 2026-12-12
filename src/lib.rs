//! pinchy — a small, fast AI coding agent that lives in your terminal.
//!
//! The crate is split into four parts:
//!
//! - [`config`] — user configuration (model, endpoint, enabled tools)
//! - [`agent`] — the tool-use loop that drives a conversation to an answer
//! - [`llm`] — model backends (Ollama today; the trait allows more)
//! - [`tools`] — capabilities the agent can call (filesystem, web, shell)
//! - [`tui`] — the streaming terminal interface

pub mod agent;
pub mod config;
pub mod llm;
pub mod tools;
pub mod tui;

pub use config::Config;
