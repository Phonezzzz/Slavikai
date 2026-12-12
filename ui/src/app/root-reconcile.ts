export class RootReconcileGuard {
  private generation = 0;

  begin(): number {
    this.generation += 1;
    return this.generation;
  }

  invalidate(): void {
    this.generation += 1;
  }

  isCurrent(generation: number): boolean {
    return generation === this.generation;
  }

  snapshot(): number {
    return this.generation;
  }
}

// An operation error may only abandon the initial load it started itself:
// deleting another chat must not close the selected chat's load boundary.
export const shouldAbandonInitialLoadOnError = (
  startedLoadGeneration: number | null,
  guard: RootReconcileGuard,
): boolean => (
  startedLoadGeneration !== null && guard.isCurrent(startedLoadGeneration)
);
