import { ChevronDown, Workflow } from 'lucide-react';

import type { SkillRunReportUi } from '../../../app/types';
import { DetailsPanel } from './details-panel';

type SkillBlockProps = {
  summary: string;
  skill: SkillRunReportUi;
  open: boolean;
  onToggle: () => void;
};

export function SkillBlock({ summary, skill, open, onToggle }: SkillBlockProps) {
  return (
    <div className="message-diagnostic message-diagnostic--skill border-0 bg-transparent shadow-none">
      <div className="message-diagnostic-summary flex items-center justify-between gap-2 px-0 py-1 text-[13px] text-zinc-400">
        <div className="message-diagnostic-left">
          <Workflow className="h-3.5 w-3.5" />
          <span>Skill</span>
          <span className="message-diagnostic-divider" />
          <span className="message-diagnostic-text">{summary}</span>
        </div>
        <button
          type="button"
          onClick={onToggle}
          className="message-diagnostic-toggle inline-flex shrink-0 items-center gap-1 rounded-full border-0 bg-transparent px-1.5 py-0.5 text-[11px] text-zinc-500 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-300"
          aria-expanded={open}
          aria-label={open ? 'Hide skill details' : 'Show skill details'}
        >
          <ChevronDown className={`h-3.5 w-3.5 transition-transform duration-150 ${open ? 'rotate-180' : ''}`} />
        </button>
      </div>
      <DetailsPanel open={open}>
        <div className="message-details-stack">
          <div className="message-diagnostic-entry border-0 bg-transparent p-0 shadow-none">
            <div className="message-diagnostic-entry-title">Skill run</div>
            <pre className="message-diagnostic-pre">{JSON.stringify(skill, null, 2)}</pre>
          </div>
        </div>
      </DetailsPanel>
    </div>
  );
}
