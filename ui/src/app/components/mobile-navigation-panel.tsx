import { useEffect, useRef, type ReactNode } from 'react';
import { useLanguage } from '../language';
import { useFocusTrap } from '../use-focus-trap';

export function MobileNavigationPanel({ open, onClose, children }: {
  open: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const { t } = useLanguage();
  const panelRef = useRef<HTMLDivElement>(null);
  useFocusTrap(open, panelRef);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    // A mobile modal must not trap the desktop sidebar after resizing.
    const handleResize = () => {
      if (window.innerWidth >= 768) onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('resize', handleResize);
    };
  }, [open, onClose]);

  return <>
    {open ? (
      <div
        className="fixed inset-0 z-30 bg-black/60 backdrop-blur-[1px] md:hidden"
        onClick={onClose}
        aria-hidden="true"
      />
    ) : null}
    <div
      id="chat-navigation-panel"
      ref={panelRef}
      role={open ? 'dialog' : undefined}
      aria-modal={open ? true : undefined}
      aria-label={open ? t('Chat navigation') : undefined}
      className={open
        ? 'fixed inset-y-0 left-0 z-40 block h-full w-[260px] max-w-[85vw] shrink-0 shadow-2xl md:static md:z-auto md:w-[260px] md:shadow-none'
        : 'hidden h-full shrink-0 md:block'}
    >
      {children}
    </div>
  </>;
}
