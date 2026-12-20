import { createContext, useContext } from 'react';
import ReactMarkdown, { defaultUrlTransform } from 'react-markdown';
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize';
import remarkGfm from 'remark-gfm';

import type { MessageRenderContext } from './types';

type MarkdownRendererProps = {
  context: MessageRenderContext;
  markdown: string;
};

const isExternalLink = (href: string): boolean => /^https?:\/\//i.test(href);

// Message markdown is untrusted content (model / tool output). An
// image in it must not auto-load from the network: the load itself
// leaks the viewer's IP, user agent and timing to an arbitrary host
// chosen by the markdown, and an http: source additionally lets the
// markdown make the viewer's browser issue cleartext requests to
// LAN or loopback services; a same-origin relative source would be
// an ambient-auth GET the viewer never chose. Only data:image and
// blob: sources render inline -- neither can reach the network.
// Everything else becomes a click-through placeholder link with the
// destination host visible before the click. The document CSP
// mirrors this boundary (img-src 'self' data: blob: in
// server/http/app.py), so a renderer regression still cannot load
// an external image. The sanitize schema therefore additionally
// allows data:/blob: in src (the default schema allows only
// http/https, which stripped inline sources and kept exactly the
// network ones); the img component below re-checks the source, so
// a non-image data: URL still never renders as an image.
const sanitizeSchema = {
  ...defaultSchema,
  protocols: {
    ...defaultSchema.protocols,
    src: [...(defaultSchema.protocols?.src ?? []), 'data', 'blob'],
  },
};

const isInlineImageSource = (src: string): boolean =>
  /^data:image\//i.test(src) || /^blob:/i.test(src);

// react-markdown's default URL transform strips blob: (and data:
// outside a small image allowlist) before the component ever sees
// the source. Keep the default transform for every URL except an
// inline image source, which the img component re-checks anyway;
// hrefs keep the default protocol allowlist untouched.
const urlTransform = (url: string, key: string): string =>
  key === 'src' && isInlineImageSource(url) ? url : defaultUrlTransform(url);

// A linked image ([![alt](img)](href)) must keep the outer link's
// destination: the placeholder for a non-inline image inside a
// link is a plain label, never a second interactive element
// nested in the existing <a> (which would also be invalid HTML
// and would send the click to the image URL instead of the page
// the markdown linked to).
const InsideLinkContext = createContext(false);

const imageHost = (src: string): string => {
  try {
    return new URL(src.startsWith('//') ? `https:${src}` : src).hostname;
  } catch {
    return '';
  }
};

export function MarkdownRenderer({ context, markdown }: MarkdownRendererProps) {
  return (
    <div className={`message-markdown message-markdown--${context}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[[rehypeSanitize, sanitizeSchema]]}
        urlTransform={urlTransform}
        components={{
          a: ({ href, children, ...props }) => {
            const normalizedHref = typeof href === 'string' ? href : '';
            const external = isExternalLink(normalizedHref);
            return (
              <InsideLinkContext.Provider value={true}>
                <a
                  {...props}
                  href={normalizedHref || undefined}
                  target={external ? '_blank' : undefined}
                  rel={external ? 'noopener noreferrer' : undefined}
                >
                  {children}
                </a>
              </InsideLinkContext.Provider>
            );
          },
          img: ({ src, alt, title }) => {
            const insideLink = useContext(InsideLinkContext);
            const normalizedSrc = typeof src === 'string' ? src.trim() : '';
            const normalizedAlt = typeof alt === 'string' ? alt.trim() : '';
            if (isInlineImageSource(normalizedSrc)) {
              return (
                <img
                  src={normalizedSrc}
                  alt={normalizedAlt}
                  title={typeof title === 'string' ? title : undefined}
                  loading="lazy"
                  referrerPolicy="no-referrer"
                  className="message-markdown-image"
                />
              );
            }
            if (!normalizedSrc) {
              return normalizedAlt ? <span>{normalizedAlt}</span> : null;
            }
            const host = imageHost(normalizedSrc);
            const label =
              normalizedAlt && host
                ? `${normalizedAlt} (${host})`
                : normalizedAlt || host || normalizedSrc;
            // Only http(s), protocol-relative and relative sources
            // become a click-through link. A non-image data: source
            // (or any other scheme the sanitize schema let through
            // in src) must not be re-emitted as an href: the href
            // protocol allowlist never approved it.
            // Browsers strip ASCII whitespace/control characters
            // from URLs, so the scheme judgement runs on the
            // stripped form: an obfuscated scheme must not pass
            // as a relative source and come back as an href.
            const schemeProbe = normalizedSrc.replace(/[\u0000-\u0020]/g, '');
            const linkable =
              isExternalLink(schemeProbe) ||
              schemeProbe.startsWith('//') ||
              !/^[a-z][a-z0-9+.-]*:/i.test(schemeProbe);
            if (!linkable || insideLink) {
              return <span>{label}</span>;
            }
            return (
              <a
                href={normalizedSrc}
                target="_blank"
                rel="noopener noreferrer"
                title={typeof title === 'string' && title ? title : normalizedSrc}
                className="message-markdown-image-link"
              >
                {label}
              </a>
            );
          },
          code: ({ className, children, ...props }) => {
            const languageClass = typeof className === 'string' ? className : '';
            const content = String(children ?? '');
            if (languageClass.includes('language-') && content.includes('\n')) {
              return (
                <code {...props} className="message-markdown-inline-code">
                  {content}
                </code>
              );
            }
            return (
              <code {...props} className="message-markdown-inline-code">
                {children}
              </code>
            );
          },
          pre: ({ children }) => (
            <pre className="message-markdown-pre">{children}</pre>
          ),
          table: ({ children }) => (
            <div className="message-markdown-table-wrap">
              <table className="message-markdown-table">{children}</table>
            </div>
          ),
        }}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  );
}
