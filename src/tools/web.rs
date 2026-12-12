//! Web tool: fetch a URL and hand back readable text.

use super::Tool;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::borrow::Cow;

/// Fetch a page and strip it down to text the model can read.
pub struct FetchUrlTool {
    http: reqwest::Client,
}

impl Default for FetchUrlTool {
    fn default() -> Self {
        Self {
            http: reqwest::Client::new(),
        }
    }
}

const MAX_TEXT_CHARS: usize = 12_000;

#[async_trait]
impl Tool for FetchUrlTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("fetch_url")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed(
            "Fetch a public http(s) URL and return its contents as plain text, with HTML tags removed.",
        )
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Absolute http:// or https:// URL to fetch."
                }
            },
            "required": ["url"]
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let url = arguments
            .get("url")
            .and_then(Value::as_str)
            .context("missing string argument `url`")?
            .to_string();
        anyhow::ensure!(
            url.starts_with("http://") || url.starts_with("https://"),
            "url must start with http:// or https:// (file: and friends are refused)"
        );

        let response = self
            .http
            .get(&url)
            .send()
            .await
            .with_context(|| format!("fetching {url}"))?;
        let status = response.status();
        anyhow::ensure!(status.is_success(), "fetching {url} returned {status}");
        let html = response
            .text()
            .await
            .with_context(|| format!("reading body of {url}"))?;

        let mut text = html_to_text(&html);
        if text.len() > MAX_TEXT_CHARS {
            text.truncate(MAX_TEXT_CHARS);
            text.push_str("\n… [truncated]");
        }
        Ok(text)
    }
}

/// Minimal, dependency-free HTML-to-text: drop scripts/styles and tags,
/// turn block boundaries into newlines, decode the entities that show up
/// in prose, and collapse whitespace. Good enough for model input, not a
/// spec-compliant parser.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(start) = rest.find('<') {
        push_run(&mut out, &rest[..start]);
        let after_tag = &rest[start..];
        let end = after_tag
            .find('>')
            .map(|position| position + 1)
            .unwrap_or(after_tag.len());
        let tag = &after_tag[..end];
        let lower = tag.to_ascii_lowercase();
        if lower.starts_with("<script") || lower.starts_with("<style") {
            if let Some(resume) = skip_block(rest, start, &lower) {
                rest = &rest[resume..];
                continue;
            }
        }
        if is_block_boundary(&lower) {
            out.push('\n');
        }
        rest = &rest[start + end..];
    }
    push_run(&mut out, rest);
    decode_entities(&squeeze_newlines(out.trim()))
}

/// Append a run of text nodes with internal whitespace collapsed to
/// single spaces.
fn push_run(out: &mut String, run: &str) {
    let collapsed = run.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return;
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push(' ');
    }
    out.push_str(&collapsed);
}

/// Tags whose closing edge should start a new line.
fn is_block_boundary(lower_tag: &str) -> bool {
    matches!(
        lower_tag,
        "<br>"
            | "<br/>"
            | "<br />"
            | "</p>"
            | "</div>"
            | "</li>"
            | "</ul>"
            | "</ol>"
            | "</table>"
            | "</tr>"
            | "</h1>"
            | "</h2>"
            | "</h3>"
            | "</h4>"
            | "</h5>"
            | "</h6>"
            | "</pre>"
            | "</blockquote>"
    )
}

/// Skip a `<script>`/`<style>` block, returning where to resume.
fn skip_block(rest: &str, start: usize, open_tag: &str) -> Option<usize> {
    let element = open_tag
        .trim_start_matches('<')
        .split_whitespace()
        .next()
        .unwrap_or_default();
    let close = format!("</{element}");
    let haystack = rest[start..].to_ascii_lowercase();
    let at = haystack.find(&close)? + start;
    let gt = rest[at..].find('>')? + at;
    Some(gt + 1)
}

/// Collapse runs of blank lines to at most one empty line.
fn squeeze_newlines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut newlines = 0usize;
    for character in text.chars() {
        if character == '\n' {
            newlines += 1;
            if newlines <= 2 {
                out.push('\n');
            }
        } else {
            newlines = 0;
            out.push(character);
        }
    }
    out
}

/// Decode the entities that actually occur in prose.
fn decode_entities(text: &str) -> String {
    text.replace(concat!("&", "lt;"), "<")
        .replace(concat!("&", "gt;"), ">")
        .replace(concat!("&", "quot;"), "\"")
        .replace(concat!("&", "apos;"), "'")
        .replace(concat!("&", "nbsp;"), " ")
        .replace(concat!("&", "amp;"), "&")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_tags_and_keeps_prose() {
        let text = html_to_text("<h1>Title</h1><p>Hello <b>world</b></p>");
        assert_eq!(text, "Title\nHello world");
    }

    #[test]
    fn removes_script_and_style_blocks() {
        let html = "<p>before</p><script>var x = '<p>nope</p>';</script><p>after</p>";
        let text = html_to_text(html);
        assert!(!text.contains("var x"), "{text}");
        assert!(!text.contains("nope"), "{text}");
        assert!(text.contains("before"));
        assert!(text.contains("after"));
    }

    #[test]
    fn decodes_entities() {
        let html = "<p>Tom &amp; Jerry &lt; 3 &quot;quotes&quot; 'single'</p>";
        let text = html_to_text(html);
        assert_eq!(text, "Tom & Jerry < 3 \"quotes\" 'single'");
    }

    #[test]
    fn collapses_whitespace() {
        let text = html_to_text("<div>  lots\n\n  of\n   space   </div>");
        assert_eq!(text, "lots of space");
    }

    #[test]
    fn block_boundaries_become_newlines() {
        let text = html_to_text("<li>one</li><li>two</li>");
        assert_eq!(text, "one\ntwo");
    }

    #[test]
    fn handles_unclosed_tags_without_panicking() {
        let text = html_to_text("<p>unclosed <b>tag");
        assert_eq!(text, "unclosed tag");
    }
}
