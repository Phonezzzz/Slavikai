import { memo, useMemo, useState } from 'react';
import { FileText } from 'lucide-react';

import { buildMessageBlocks } from './block-factory';
import { CodeBlock } from './blocks/code-block';
import { DecisionBlock } from './blocks/decision-block';
import { TextBlock } from './blocks/text-block';
import { SkillBlock } from './blocks/skill-block';
import { ToolBlock } from './blocks/tool-block';
import { VerifierBlock } from './blocks/verifier-block';
import type { MessageBlock, MessageRendererProps } from './types';

const detailsKey = (messageId: string, blockId: string): string => `${messageId}:${blockId}`;
const USER_COLLAPSE_CHAR_LIMIT = 1200;
const USER_COLLAPSE_LINE_LIMIT = 14;

const shouldCollapseUserContent = (content: string): boolean => {
  if (content.length > USER_COLLAPSE_CHAR_LIMIT) {
    return true;
  }
  return content.split(/\r\n|\r|\n/).length > USER_COLLAPSE_LINE_LIMIT;
};

const isRenderableTextBlock = (block: MessageBlock): block is Extract<MessageBlock, { kind: 'text' }> => {
  return block.kind === 'text';
};

const isRenderableCodeBlock = (block: MessageBlock): block is Extract<MessageBlock, { kind: 'code' }> => {
  return block.kind === 'code';
};

const isRenderableToolBlock = (block: MessageBlock): block is Extract<MessageBlock, { kind: 'tool' }> => {
  return block.kind === 'tool';
};

const isRenderableVerifierBlock = (
  block: MessageBlock,
): block is Extract<MessageBlock, { kind: 'verifier' }> => {
  return block.kind === 'verifier';
};

const isRenderableSkillBlock = (
  block: MessageBlock,
): block is Extract<MessageBlock, { kind: 'skill' }> => {
  return block.kind === 'skill';
};

export const MessageRenderer = memo(function MessageRenderer({
  context,
  message,
  decisionBusy = false,
  decisionError = null,
  onDecisionRespond,
}: MessageRendererProps) {
  const [detailsOpenByKey, setDetailsOpenByKey] = useState<Record<string, boolean>>({});
  const [userMessageExpanded, setUserMessageExpanded] = useState(false);

  const blocks = useMemo(() => buildMessageBlocks(context, message), [context, message]);

  if (message.kind === 'decision') {
    return (
      <DecisionBlock
        decision={message.decision}
        busy={decisionBusy}
        error={decisionError}
        onRespond={onDecisionRespond}
      />
    );
  }

  const isUser = message.message.role === 'user';
  const meta = message.meta ?? message.message.runtimeMeta;
  const trace = context === 'chat' && message.message.role === 'assistant'
    && (meta?.isFinal ?? !message.message.transient) && !blocks.some(isRenderableToolBlock)
    ? meta?.traceId?.trim() : undefined;
  const traceKey = 'response-' + trace;
  const attachments = message.message.attachments ?? [];
  const collapseUserMessage =
    context === 'chat' && isUser && shouldCollapseUserContent(message.message.content);
  const userContentCollapsed = collapseUserMessage && !userMessageExpanded;

  const toggleDetails = (blockId: string) => {
    const key = detailsKey(message.message.messageId, blockId);
    setDetailsOpenByKey((prev) => ({
      ...prev,
      [key]: !prev[key],
    }));
  };

  return (
    <div
      className={`message-renderer message-renderer--${context} ${
        isUser ? 'message-renderer--user' : 'message-renderer--assistant'
      }`}
    >
      <div className={`message-card min-w-0 ${context === 'chat' && !isUser ? 'w-full' : ''}`}>
        <div
          className={`message-card-content ${
            userContentCollapsed ? 'message-card-content--collapsed' : ''
          }`}
        >
          {blocks.map((block) => {
            if (isRenderableTextBlock(block)) {
              return <TextBlock key={block.id} context={context} markdown={block.markdown} />;
            }
            if (isRenderableCodeBlock(block)) {
              return (
                <CodeBlock
                  key={block.id}
                  context={context}
                  language={block.language}
                  code={block.code}
                  isFinal={block.isFinal}
                />
              );
            }
            if (isRenderableToolBlock(block)) {
              const key = detailsKey(message.message.messageId, block.id);
              return (
                <ToolBlock
                  key={block.id}
                  traceId={block.traceId}
                  summary={block.summary}
                  report={block.report}
                  activity={block.activity}
                  open={Boolean(detailsOpenByKey[key])}
                  onToggle={() => toggleDetails(block.id)}
                />
              );
            }
            if (isRenderableSkillBlock(block)) {
              const key = detailsKey(message.message.messageId, block.id);
              return (
                <SkillBlock
                  key={block.id}
                  summary={block.summary}
                  skill={block.skill}
                  open={Boolean(detailsOpenByKey[key])}
                  onToggle={() => toggleDetails(block.id)}
                />
              );
            }
            if (isRenderableVerifierBlock(block)) {
              const key = detailsKey(message.message.messageId, block.id);
              return (
                <VerifierBlock
                  key={block.id}
                  summary={block.summary}
                  verifier={block.verifier}
                  traceId={block.traceId}
                  open={Boolean(detailsOpenByKey[key])}
                  onToggle={() => toggleDetails(block.id)}
                />
              );
            }
            return null;
          })}

          {attachments.length > 0 ? (
            <div className="message-attachments-row flex flex-wrap gap-1.5">
              {attachments.map((attachment, index) => (
                <div
                  key={`${attachment.name}-${index}`}
                  className="message-attachment inline-flex max-w-full items-center gap-1.5 rounded-full bg-zinc-800 px-2.5 py-1 text-xs text-zinc-300"
                  title={`${attachment.name} (${attachment.mime})`}
                >
                  <FileText className="h-3.5 w-3.5" />
                  <span className="truncate">{attachment.name}</span>
                </div>
              ))}
            </div>
          ) : null}
        </div>
        {trace && (
          <ToolBlock
            traceId={trace}
            summary="Response details"
            report={null}
            neutral
            open={Boolean(detailsOpenByKey[detailsKey(message.message.messageId, traceKey)])}
            onToggle={() => toggleDetails(traceKey)}
          />
        )}
        {collapseUserMessage ? (
          <button
            type="button"
            className="message-user-expand text-xs text-zinc-400 transition-colors duration-150 hover:text-zinc-200"
            aria-expanded={userMessageExpanded}
            onClick={() => setUserMessageExpanded((expanded) => !expanded)}
          >
            {userMessageExpanded ? 'Свернуть' : 'Развернуть'}
          </button>
        ) : null}
      </div>
    </div>
  );
});
