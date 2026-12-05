import type { ReactNode } from 'react';

// A read-only code block with light syntax colours for the formats the studio
// shows: YAML (job configs), TOML (Codex's config) and JSON (MCP configs).
// Line by line, no dependency: keys, section headers, strings, numbers,
// booleans and comments.

export type CodeLang = 'yaml' | 'toml' | 'json' | 'text';

const valueToken = /("(?:[^"\\]|\\.)*"?|'[^']*'?)|(-?\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\b)|\b(true|false|null|~)\b|(\s#.*$)/gi;

/** A value's tokens; plain: what unmarked text is (YAML's bare scalars are strings). */
function value(v: string, plain: string, key: string): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  let n = 0;
  for (const m of v.matchAll(valueToken)) {
    if (m.index! > last)
      out.push(
        <span key={`${key}p${n++}`} className={plain || undefined}>
          {v.slice(last, m.index)}
        </span>,
      );
    const cls = m[1] ? 'tk-str' : m[2] ? 'tk-num' : m[3] ? 'tk-bool' : 'tk-com';
    out.push(
      <span key={`${key}t${n++}`} className={cls}>
        {m[0]}
      </span>,
    );
    last = m.index! + m[0].length;
  }
  if (last < v.length)
    out.push(
      <span key={`${key}p${n++}`} className={plain || undefined}>
        {v.slice(last)}
      </span>,
    );
  return out;
}

/** A YAML bare string, with a trailing comment apart. */
function bareString(v: string): ReactNode {
  const m = /^(.*?)(\s#.*)?$/.exec(v)!;
  return (
    <>
      <span className="tk-str">{m[1]}</span>
      {m[2] && <span className="tk-com">{m[2]}</span>}
    </>
  );
}

function yamlLine(l: string, i: number): ReactNode {
  if (/^\s*#/.test(l)) return <span className="tk-com">{l}</span>;
  const m = /^(\s*)(-\s+)?([^\s#'"][^:#]*?|"[^"]*"|'[^']*')(:)(\s+|$)(.*)$/.exec(l);
  if (!m) {
    const d = /^(\s*)(-\s+)?(.*)$/.exec(l)!;
    return (
      <>
        {d[1]}
        {d[2] && <span className="tk-punc">{d[2]}</span>}
        {value(d[3], 'tk-str', `l${i}`)}
      </>
    );
  }
  // a bare scalar that is a number or a boolean reads as one, else as a string
  const bare = /^-?\d+(\.\d+)?(e[-+]?\d+)?$|^(true|false|null|~)$/i.test(m[6].trim());
  return (
    <>
      {m[1]}
      {m[2] && <span className="tk-punc">{m[2]}</span>}
      <span className="tk-key">{m[3]}</span>
      <span className="tk-punc">{m[4]}</span>
      {m[5]}
      {bare || /^["'[{]/.test(m[6]) ? value(m[6], '', `l${i}`) : bareString(m[6])}
    </>
  );
}

function tomlLine(l: string, i: number): ReactNode {
  if (/^\s*#/.test(l)) return <span className="tk-com">{l}</span>;
  if (/^\s*\[\[?[^\]]+\]\]?\s*$/.test(l)) return <span className="tk-sec">{l}</span>;
  const m = /^(\s*)([A-Za-z0-9_.\-"']+)(\s*=\s*)(.*)$/.exec(l);
  if (!m) return value(l, '', `l${i}`);
  return (
    <>
      {m[1]}
      <span className="tk-key">{m[2]}</span>
      <span className="tk-punc">{m[3]}</span>
      {value(m[4], '', `l${i}`)}
    </>
  );
}

function jsonLine(l: string, i: number): ReactNode {
  const m = /^(\s*)("(?:[^"\\]|\\.)*")(\s*:\s*)(.*)$/.exec(l);
  if (!m) return value(l, '', `l${i}`);
  return (
    <>
      {m[1]}
      <span className="tk-key">{m[2]}</span>
      <span className="tk-punc">{m[3]}</span>
      {value(m[4], '', `l${i}`)}
    </>
  );
}

export function Code({ text, lang, className }: { text: string; lang: CodeLang; className?: string }) {
  const line = lang === 'yaml' ? yamlLine : lang === 'toml' ? tomlLine : lang === 'json' ? jsonLine : null;
  const lines = text.split('\n');
  return (
    <pre className={`code-block${className ? ` ${className}` : ''}`}>
      {line
        ? lines.map((l, i) => (
            <span key={i}>
              {line(l, i)}
              {i < lines.length - 1 ? '\n' : ''}
            </span>
          ))
        : text}
    </pre>
  );
}
