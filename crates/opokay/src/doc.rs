//! The text of a document to summarize, in sections: an EPUB's chapters (its spine, split
//! at headings), a PDF's pages (`pdftotext` from poppler), or a text file's paragraphs.

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};

/// A part of a document in reading order, with its heading or page if it has one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub title: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Document {
    pub title: String,
    /// Whether `title` is the document's own (a PDF's or EPUB's metadata, a Markdown file's
    /// first heading) rather than a guess (a PDF's first line, the file's name): a guess is
    /// asked of the model before the document is read ([`title_prompt`]).
    pub title_known: bool,
    /// The largest text on a PDF's first pages (its cover or title page, if they have text), as
    /// clues to its title; empty when the title is known.
    pub title_clues: Vec<String>,
    pub sections: Vec<Section>,
}

impl Document {
    /// The title in quotes, marked when it is a guess (the model is asked for it then).
    pub fn shown_title(&self) -> String {
        if self.title_known { format!("「{}」", self.title) } else { format!("「{}」 (a guess)", self.title) }
    }
}

/// Reads `path` by its extension: `.epub`, `.pdf`, else UTF-8 text.
pub fn open(path: &Path) -> Result<Document> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("document").to_string();
    let doc = match ext.as_str() {
        "epub" => epub(path, &stem)?,
        "pdf" => pdf(path, &stem)?,
        _ => {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            // (a Markdown file's title is its first heading)
            let heading = text.lines().map(str::trim).find(|l| !l.is_empty()).and_then(|l| l.strip_prefix("# "));
            let title_known = heading.is_some();
            let title = heading.map_or(stem, |h| h.trim().to_string());
            let sections = vec![Section { title: None, text: clean(&text) }];
            Document { title, title_known, title_clues: Vec::new(), sections }
        }
    };
    let mut doc = doc;
    if let Some(t) = listed_title(path)? {
        (doc.title, doc.title_known, doc.title_clues) = (t, true, Vec::new());
    }
    let chars: usize = doc.sections.iter().map(|s| s.text.chars().count()).sum();
    ensure!(chars > 0, "no text in {}", path.display());
    Ok(doc)
}

/// The file in a documents' directory that names their titles: a line per document, its file
/// name, a tab and its title (`#` begins a comment). A title there is taken over the
/// document's own and the model's.
pub const TITLES: &str = "titles.tsv";

/// The title [`TITLES`] beside `path` gives it, if any.
fn listed_title(path: &Path) -> Result<Option<String>> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return Ok(None) };
    let list = path.with_file_name(TITLES);
    let text = match std::fs::read_to_string(&list) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", list.display())),
    };
    Ok(title_in_list(&text, name))
}

/// `name`'s title in the text of a [`TITLES`] file.
fn title_in_list(text: &str, name: &str) -> Option<String> {
    text.lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| l.split_once('\t'))
        .find(|(f, _)| f.trim() == name)
        .map(|(_, t)| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

/// A PDF's text page by page, from `pdftotext` (its pages end with a form feed).
fn pdf(path: &Path, stem: &str) -> Result<Document> {
    let out = std::process::Command::new("pdftotext")
        .args(["-enc", "UTF-8"])
        .arg(path)
        .arg("-")
        .output()
        .context("running pdftotext (poppler-utils) to read the PDF")?;
    ensure!(out.status.success(), "pdftotext failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    let text = String::from_utf8_lossy(&out.stdout);
    let meta = pdf_title(path).filter(|t| !garbled(t, &text));
    let title_known = meta.is_some();
    let title = meta.or_else(|| first_line(&text)).unwrap_or_else(|| stem.to_string());
    let title_clues = if title_known { Vec::new() } else { pdf_large_lines(path) };
    let doc = Document { title, title_known, title_clues, sections: pdf_pages(&text) };
    let chars: usize = doc.sections.iter().map(|s| s.text.chars().count()).sum();
    let pages = text.matches('\u{c}').count().max(1);
    if chars < 20 * pages {
        let ocr = ocr_path(path, stem);
        let text = match read_if_exists(&ocr)? {
            Some(t) => t,
            None => {
                // (a scan: read now with NDL OCR-Lite's models, the text kept beside it for next time)
                eprintln!("[{}: almost no text ({chars} characters in {pages} pages), a scan: OCR]", path.display());
                let models = crate::ocr::models(crate::ocr::threads())
                    .with_context(|| format!("{} has almost no text: a scanned PDF needs OCR first", path.display()))?;
                let t = crate::ocr::pdf_text(&models, path, 300)?;
                match crate::ocr::write(&ocr, &t) {
                    Ok(()) => eprintln!("[ocr: the text kept in {}]", ocr.display()),
                    Err(e) => eprintln!("[ocr: the text not kept: {e:#}]"),
                }
                t
            }
        };
        let title_known = doc.title_known;
        let title = if title_known { doc.title } else { first_line(&text).unwrap_or_else(|| stem.to_string()) };
        return Ok(Document { title, title_known, title_clues: Vec::new(), sections: pdf_pages(&text) });
    }
    Ok(doc)
}

/// Where a scanned PDF's OCR text goes: `ocr/STEM.txt` beside it, its pages ending with a form
/// feed as `pdftotext`'s (`scripts/docs.sh ocr` writes it).
pub fn ocr_path(pdf: &Path, stem: &str) -> std::path::PathBuf {
    pdf.with_file_name("ocr").join(format!("{stem}.txt"))
}

fn read_if_exists(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// The `Title` of `pdfinfo`, if it has one.
fn pdf_title(path: &Path) -> Option<String> {
    let out = std::process::Command::new("pdfinfo").args(["-enc", "UTF-8"]).arg(path).output().ok()?;
    let info = String::from_utf8_lossy(&out.stdout);
    let t = info.lines().find_map(|l| l.strip_prefix("Title:"))?.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// Whether a PDF's `Title` is a CJK title in a legacy encoding (EUC-JP, Shift_JIS) that
/// `pdfinfo` read as PDFDocEncoding: Latin-1 letters (or U+FFFD) and no CJK, while the text
/// has CJK.
fn garbled(title: &str, text: &str) -> bool {
    let cjk = |c: char| matches!(c, '\u{3000}'..='\u{9fff}' | '\u{ff00}'..='\u{ffef}');
    let latin = title.chars().any(|c| ('\u{80}'..='\u{ff}').contains(&c) || c == '\u{fffd}');
    latin && !title.chars().any(cjk) && text.chars().any(cjk)
}

/// The text's first line, as a title (a PDF's first page usually starts with it).
fn first_line(text: &str) -> Option<String> {
    let l = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    (l.chars().count() <= 80).then(|| l.to_string())
}

/// The pages [`pdf_large_lines`] looks at.
const CLUE_PAGES: usize = 4;

/// The lines of the largest text on a PDF's first pages (`pdftotext -bbox-layout`: a line's
/// size is its tallest word's), larger than the body text, the largest first (at most 8).
fn pdf_large_lines(path: &Path) -> Vec<String> {
    let Ok(out) = std::process::Command::new("pdftotext")
        .args(["-enc", "UTF-8", "-f", "1", "-l", &CLUE_PAGES.to_string(), "-bbox-layout"])
        .arg(path)
        .arg("-")
        .output()
    else {
        return Vec::new();
    };
    large_lines(&String::from_utf8_lossy(&out.stdout))
}

/// [`pdf_large_lines`] of `pdftotext -bbox-layout`'s XHTML.
fn large_lines(xml: &str) -> Vec<String> {
    let num = |t: &str, a: &str| attr(t, a).and_then(|v| v.parse::<f64>().ok());
    let mut lines: Vec<(f64, String)> = Vec::new();
    for line in xml.split("<line").skip(1) {
        let line = line.split("</line>").next().unwrap_or("");
        let mut height: f64 = 0.0;
        let mut text = String::new();
        for w in line.split("<word").skip(1) {
            let Some((tag, rest)) = w.split_once('>') else { continue };
            if let (Some(y0), Some(y1)) = (num(tag, "yMin"), num(tag, "yMax")) {
                height = height.max(y1 - y0);
            }
            let word = unescape(rest.split("</word>").next().unwrap_or("")).trim().to_string();
            // (no space between Japanese words)
            if !text.is_empty() && !(text.ends_with(is_cjk) || word.starts_with(is_cjk)) {
                text.push(' ');
            }
            text.push_str(&word);
        }
        let text = text.trim().to_string();
        if height > 0.0 && !text.is_empty() {
            lines.push((height, text));
        }
    }
    if lines.is_empty() {
        return Vec::new();
    }
    // (the body text's size: the median of the lines')
    let mut sizes: Vec<f64> = lines.iter().map(|l| l.0).collect();
    sizes.sort_by(f64::total_cmp);
    let body = sizes[sizes.len() / 2];
    lines.retain(|(h, t)| *h >= body * 1.3 && t.chars().count() <= 80 && !t.contains("....."));
    lines.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut seen = Vec::new();
    for (_, t) in lines {
        if !seen.contains(&t) {
            seen.push(t);
        }
    }
    seen.truncate(8);
    seen
}

/// Characters of the document's beginning and end [`title_prompt`] shows.
const CLUE_CHARS: usize = 2500;

/// The request for a document's title, when it is not known: the largest text of its first
/// pages, its beginning (a cover, a title page, a preface) and its end (a colophon names the
/// title, the author and the publisher).
pub fn title_prompt(doc: &Document) -> String {
    let all: Vec<&str> = doc.sections.iter().map(|s| s.text.as_str()).collect();
    let text = all.join("\n\n");
    let chars: Vec<char> = text.chars().collect();
    let head: String = chars.iter().take(CLUE_CHARS).collect();
    let tail: String =
        if chars.len() > 2 * CLUE_CHARS { chars[chars.len() - CLUE_CHARS..].iter().collect() } else { String::new() };
    let mut p = String::from(
        "次は、ある文書（本）の書名を確かめるための抜粋です。表紙や扉、冒頭、末尾の奥付などを手がかりに、この文書の書名を\
         答えてください。副題があれば書名に続けて含めてください。書名だけを1行で書き、説明やかぎ括弧は付けないでください。\
         「はじめに」「まえがき」のような章の見出しや著者名は書名ではありません。",
    );
    if !doc.title_clues.is_empty() {
        p.push_str("\n\n## 最初のページの大きな文字（大きい順）\n");
        for c in &doc.title_clues {
            p.push_str(&format!("- {c}\n"));
        }
    }
    p.push_str(&format!("\n## 冒頭\n{head}\n"));
    if !tail.is_empty() {
        p.push_str(&format!("\n## 末尾\n{tail}\n"));
    }
    p
}

/// The title in a reply to [`title_prompt`]: its first line, without quotes or a label, or
/// none if it does not look like one.
pub fn title_from_reply(reply: &str) -> Option<String> {
    let l = reply.lines().map(str::trim).find(|l| !l.is_empty())?;
    let l = l.trim_start_matches('#').trim().trim_matches('*').trim();
    let l = ["書名：", "書名:", "タイトル：", "タイトル:"].iter().fold(l, |l, p| l.strip_prefix(p).unwrap_or(l)).trim();
    let l = l.trim_matches(|c| matches!(c, '「' | '」' | '『' | '』' | '"' | '“' | '”')).trim();
    let n = l.chars().count();
    (n > 0 && n <= 120).then(|| l.to_string())
}

/// `pdftotext`'s output as sections of one page each (`p. N`), empty pages left out.
fn pdf_pages(text: &str) -> Vec<Section> {
    text.split('\u{c}')
        .enumerate()
        .map(|(i, p)| Section { title: Some(format!("p. {}", i + 1)), text: clean(&join_lines(p)) })
        .filter(|s| !s.text.is_empty())
        .collect()
}

/// A page's lines joined back into paragraphs: a line break inside a paragraph of Japanese
/// goes away, one between words of a Latin script becomes a space. A line much shorter than
/// the page's longest (a heading, the end of a paragraph) and a blank line end a paragraph.
fn join_lines(page: &str) -> String {
    let width = |l: &str| l.chars().map(|c| if is_cjk(c) { 2 } else { 1 }).sum::<usize>();
    let longest = page.lines().map(|l| width(l.trim())).max().unwrap_or(0);
    let mut out = String::new();
    let mut ended = true;
    for line in page.lines().map(str::trim) {
        if line.is_empty() {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push_str(if out.ends_with('\n') { "\n" } else { "\n\n" });
            }
            ended = true;
            continue;
        }
        match (out.chars().last(), line.chars().next()) {
            (Some(prev), Some(next)) if !ended && prev != '\n' => {
                if !(is_cjk(prev) || is_cjk(next)) {
                    out.push(' ');
                }
            }
            (Some(_), _) if !out.ends_with('\n') => out.push('\n'),
            _ => {}
        }
        out.push_str(line);
        ended = width(line) * 10 < longest * 8;
    }
    out
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3000..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0xff00..=0xffef)
}

/// Whitespace tidied: lines trimmed, runs of blank lines to one.
fn clean(text: &str) -> String {
    let mut out = String::new();
    let mut blank = false;
    for line in text.lines().map(|l| l.trim()) {
        if line.is_empty() {
            blank = !out.is_empty();
            continue;
        }
        if !out.is_empty() {
            out.push_str(if blank { "\n\n" } else { "\n" });
        }
        out.push_str(line);
        blank = false;
    }
    out
}

/// An EPUB's documents in spine order (`META-INF/container.xml` names the package, whose
/// manifest and spine give them), each split at its headings.
fn epub(path: &Path, stem: &str) -> Result<Document> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut zip = zip::ZipArchive::new(file).context("reading the EPUB (a zip archive)")?;
    let mut read = |name: &str| -> Result<String> {
        let mut f = zip.by_name(name).with_context(|| format!("{name} missing from the EPUB"))?;
        let mut s = String::new();
        f.read_to_string(&mut s).with_context(|| format!("reading {name}"))?;
        Ok(s)
    };
    let container = read("META-INF/container.xml")?;
    let opf_path = tags(&container, "rootfile")
        .find_map(|t| attr(t, "full-path"))
        .context("the EPUB's container names no package")?;
    let opf = read(&opf_path)?;
    let base = opf_path.rsplit_once('/').map_or(String::new(), |(d, _)| format!("{d}/"));
    let title = between(&opf, "dc:title").map(|t| unescape(&strip_tags(&t))).filter(|t| !t.trim().is_empty());
    let items: Vec<(String, String)> =
        tags(&opf, "item").filter_map(|t| Some((attr(t, "id")?, attr(t, "href")?))).collect();
    let mut sections = Vec::new();
    for idref in tags(&opf, "itemref").filter_map(|t| attr(t, "idref")) {
        let Some((_, href)) = items.iter().find(|(id, _)| *id == idref) else { continue };
        let name = resolve(&base, &percent_decode(href));
        let Ok(xhtml) = read(&name) else { continue };
        sections.extend(html_sections(&xhtml));
    }
    let title_known = title.is_some();
    let title = title.map(|t| t.trim().to_string()).unwrap_or_else(|| stem.to_string());
    Ok(Document { title, title_known, title_clues: Vec::new(), sections })
}

/// `href` relative to the directory `base` (ending in `/`), with `..` taken away.
fn resolve(base: &str, href: &str) -> String {
    let href = href.split('#').next().unwrap_or(href);
    let mut parts: Vec<&str> = base.split('/').filter(|p| !p.is_empty()).collect();
    for p in href.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    parts.join("/")
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(v) = u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The start tags named `name` (`<name ...>`, `<name .../>`, also with a namespace prefix),
/// as their inside.
fn tags<'a>(xml: &'a str, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
    xml.split('<').skip(1).filter_map(move |t| {
        let inner = t.split('>').next()?;
        let tag = inner.split(|c: char| c.is_whitespace() || c == '/').next()?;
        let local = tag.rsplit(':').next()?;
        (local == name).then_some(inner)
    })
}

/// The value of attribute `name` in a tag's inside.
fn attr(tag: &str, name: &str) -> Option<String> {
    let mut rest = tag;
    while let Some(i) = rest.find(name) {
        let before = rest[..i].chars().last();
        let after = rest[i + name.len()..].trim_start();
        rest = &rest[i + name.len()..];
        if before.is_some_and(|c| !c.is_whitespace()) {
            continue;
        }
        let Some(v) = after.strip_prefix('=') else { continue };
        let v = v.trim_start();
        let q = v.chars().next()?;
        if q != '"' && q != '\'' {
            continue;
        }
        let end = v[1..].find(q)?;
        return Some(unescape(&v[1..1 + end]));
    }
    None
}

/// The inside of the first element `name` (by local name).
fn between(xml: &str, name: &str) -> Option<String> {
    let start = xml.find(&format!("<{name}"))?;
    let open_end = start + xml[start..].find('>')? + 1;
    let close = xml[open_end..].find(&format!("</{name}"))?;
    Some(xml[open_end..open_end + close].to_string())
}

fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for c in s.chars() {
        match c {
            '<' => inside = true,
            '>' => inside = false,
            c if !inside => out.push(c),
            _ => {}
        }
    }
    out
}

/// XML's entities and character references.
fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let Some(end) = rest.find(';').filter(|&e| e <= 10) else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let ent = &rest[1..end];
        let c = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            e if e.starts_with("#x") || e.starts_with("#X") => {
                u32::from_str_radix(&e[2..], 16).ok().and_then(char::from_u32)
            }
            e if e.starts_with('#') => e[1..].parse().ok().and_then(char::from_u32),
            _ => None,
        };
        match c {
            Some(c) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// An XHTML document's body as text, split at its headings (`h1`..`h5`): paragraphs and
/// line breaks kept, ruby readings (`rt`, `rp`), scripts and styles left out.
fn html_sections(html: &str) -> Vec<Section> {
    let body = match html.find("<body") {
        Some(i) => &html[i..],
        None => html,
    };
    let mut sections = vec![Section { title: None, text: String::new() }];
    let mut text = String::new();
    let mut heading: Option<String> = None;
    let mut skip = 0usize;
    let mut rest = body;
    let flush = |sections: &mut Vec<Section>, text: &mut String| {
        let t = clean(text);
        if !t.is_empty() {
            let last = sections.last_mut().unwrap();
            if !last.text.is_empty() {
                last.text.push_str("\n\n");
            }
            last.text.push_str(&t);
        }
        text.clear();
    };
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            if skip == 0 {
                let t = unescape(rest);
                match &mut heading {
                    Some(h) => h.push_str(&t),
                    None => text.push_str(&t),
                }
            }
            break;
        };
        if skip == 0 {
            let t = unescape(&rest[..lt]);
            match &mut heading {
                Some(h) => h.push_str(&t),
                None => text.push_str(&t),
            }
        }
        rest = &rest[lt..];
        let Some(gt) = rest.find('>') else { break };
        let tag = &rest[1..gt];
        rest = &rest[gt + 1..];
        let closing = tag.starts_with('/');
        let name = tag
            .trim_start_matches('/')
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("")
            .rsplit(':')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let self_closing = tag.ends_with('/');
        match name.as_str() {
            "rt" | "rp" | "script" | "style" | "head" if !self_closing => {
                if closing {
                    skip = skip.saturating_sub(1);
                } else {
                    skip += 1;
                }
            }
            "h1" | "h2" | "h3" | "h4" | "h5" if skip == 0 => {
                if closing {
                    if let Some(h) = heading.take() {
                        let h = clean(&h).replace('\n', " ");
                        if !h.is_empty() {
                            flush(&mut sections, &mut text);
                            sections.push(Section { title: Some(h), text: String::new() });
                        }
                    }
                } else {
                    heading = Some(String::new());
                }
            }
            "br" | "p" | "div" | "li" | "tr" | "h6" | "blockquote" | "section" | "table" => {
                let t = match &mut heading {
                    Some(h) => h,
                    None => &mut text,
                };
                t.push('\n');
                if name == "p" && closing {
                    t.push('\n');
                }
            }
            _ => {}
        }
    }
    flush(&mut sections, &mut text);
    sections.retain(|s| !s.text.is_empty() || s.title.is_some());
    // (a heading without text after it is the title of the next part, or nothing)
    let mut out: Vec<Section> = Vec::new();
    for s in sections {
        match out.last_mut() {
            Some(prev) if prev.text.is_empty() => {
                let t = [prev.title.take(), s.title].into_iter().flatten().collect::<Vec<_>>().join(" / ");
                *prev = Section { title: (!t.is_empty()).then_some(t), text: s.text };
            }
            _ => out.push(s),
        }
    }
    out.retain(|s| !s.text.is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scanned_pdfs_ocr_text_is_in_ocr_beside_it() {
        assert_eq!(ocr_path(Path::new("d/pdf/a b.pdf"), "a b"), Path::new("d/pdf/ocr/a b.txt"));
        // (its pages, ending with form feeds, are the PDF's pages)
        let pages = pdf_pages("one\n\u{c}\n\u{c}three\n\u{c}");
        assert_eq!(pages.iter().map(|p| p.title.as_deref().unwrap()).collect::<Vec<_>>(), ["p. 1", "p. 3"]);
    }

    #[test]
    fn html_keeps_paragraphs_and_drops_ruby() {
        let html = r#"<html><head><title>x</title><style>p{}</style></head><body>
<h1>第一章</h1><p>親譲りの<ruby>無鉄砲<rp>（</rp><rt>むてっぽう</rt><rp>）</rp></ruby>で&amp;</p>
<p>二行目<br/>三行目</p><h2>第二章</h2><p>&#x5B50;供&#20379;</p></body></html>"#;
        let s = html_sections(html);
        assert_eq!(
            s,
            [
                Section {
                    title: Some("第一章".into()), text: "親譲りの無鉄砲で&\n\n二行目\n三行目".into()
                },
                Section { title: Some("第二章".into()), text: "子供供".into() },
            ]
        );
    }

    #[test]
    fn package_parts() {
        let opf = r#"<package><metadata><dc:title>坊っちゃん</dc:title></metadata><manifest>
<item id="c1" href="text/ch%201.xhtml" media-type="application/xhtml+xml"/>
<item media-type="x" href='b.xhtml' id='c2'/></manifest><spine><itemref idref="c2"/><itemref idref="c1"/></spine></package>"#;
        let spine: Vec<String> = tags(opf, "itemref").filter_map(|t| attr(t, "idref")).collect();
        assert_eq!(spine, ["c2", "c1"]);
        let hrefs: Vec<String> = tags(opf, "item").filter_map(|t| attr(t, "href")).collect();
        assert_eq!(hrefs, ["text/ch%201.xhtml", "b.xhtml"]);
        assert_eq!(between(opf, "dc:title").as_deref(), Some("坊っちゃん"));
    }

    #[test]
    fn the_largest_lines_are_title_clues() {
        let line = |h: f64, words: &[&str]| {
            let w: String = words
                .iter()
                .map(|w| format!(r#"<word xMin="0" yMin="10" xMax="5" yMax="{}">{w}</word>"#, 10.0 + h))
                .collect();
            format!("<line xMin=\"0\">{w}</line>")
        };
        let body: Vec<String> = (0..6).map(|_| line(10.0, &["本文", "です"])).collect();
        let xml = format!(
            "<page>{}{}{}{}</page>",
            line(40.0, &["大きな", "書名"]),
            body.join(""),
            line(20.0, &["Sub", "Title", "&amp;", "副題"]),
            line(30.0, &["目次........", "3"])
        );
        assert_eq!(large_lines(&xml), ["大きな書名", "Sub Title &副題"]);
    }

    #[test]
    fn titles_are_listed_by_file_name() {
        let list = "# file\ttitle\na.pdf\t本の名前 2026\n b.pdf \t  別の本 \nc.pdf\t\n";
        assert_eq!(title_in_list(list, "a.pdf").as_deref(), Some("本の名前 2026"));
        assert_eq!(title_in_list(list, "b.pdf").as_deref(), Some("別の本"));
        assert_eq!(title_in_list(list, "c.pdf"), None);
        assert_eq!(title_in_list(list, "file"), None);
    }

    #[test]
    fn a_title_is_taken_from_the_reply() {
        assert_eq!(title_from_reply("\n「本の名前 副題」\n説明").as_deref(), Some("本の名前 副題"));
        assert_eq!(title_from_reply("**書名：Book**").as_deref(), Some("Book"));
        assert_eq!(title_from_reply("  \n").as_deref(), None);
        assert_eq!(resolve("OEBPS/", &percent_decode("text/ch%201.xhtml")), "OEBPS/text/ch 1.xhtml");
        assert_eq!(resolve("OEBPS/text/", "../img/a.xhtml#p1"), "OEBPS/img/a.xhtml");
    }

    #[test]
    fn pdf_lines_join_into_paragraphs() {
        let text = "見出し\n一行目の途中で折り返し\nた文。\n\nNext line of words\nin English.\n\u{c}\n\u{c}二ページ目";
        let pages = pdf_pages(text);
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].text, "見出し\n一行目の途中で折り返した文。\n\nNext line of words in English.");
        assert_eq!(pages[1].title.as_deref(), Some("p. 3"));
        assert!(garbled("Book \u{cb}\u{dc}\u{fffd}", "本文"));
        assert!(!garbled("はじめる！Cucumber", "本文"));
        assert!(!garbled("Caf\u{e9}", "plain text"));
        assert_eq!(first_line("\n  題名 \n著者").as_deref(), Some("題名"));
    }

    #[test]
    fn an_epub_reads_in_spine_order() {
        let dir = std::env::temp_dir().join(format!("opokay-epub-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.epub");
        {
            use std::io::Write;
            let mut z = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
            let o = zip::write::SimpleFileOptions::default();
            let mut put = |name: &str, s: &str| {
                z.start_file(name, o).unwrap();
                z.write_all(s.as_bytes()).unwrap();
            };
            put("mimetype", "application/epub+zip");
            put(
                "META-INF/container.xml",
                r#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#,
            );
            put(
                "OEBPS/content.opf",
                r#"<package><metadata><dc:title>本</dc:title></metadata><manifest><item id="a" href="a.xhtml"/><item id="b" href="b.xhtml"/></manifest><spine><itemref idref="b"/><itemref idref="a"/></spine></package>"#,
            );
            put("OEBPS/a.xhtml", "<html><body><h1>二</h1><p>後</p></body></html>");
            put("OEBPS/b.xhtml", "<html><body><h1>一</h1><p>先</p></body></html>");
            z.finish().unwrap();
        }
        let d = open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(d.title, "本");
        let titles: Vec<_> = d.sections.iter().map(|s| (s.title.clone().unwrap(), s.text.clone())).collect();
        assert_eq!(titles, [("一".to_string(), "先".to_string()), ("二".to_string(), "後".to_string())]);
    }
}
