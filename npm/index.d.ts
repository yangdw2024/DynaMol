import type { ChildProcess, SpawnOptions } from 'node:child_process';

export declare const VERSION: string;
export declare function findBinary(): string | null;
export declare function isInstalled(): boolean;
export declare function runDynamol(args?: string[], options?: SpawnOptions): ChildProcess;

declare const _default: {
  VERSION: string;
  findBinary: typeof findBinary;
  isInstalled: typeof isInstalled;
  runDynamol: typeof runDynamol;
};

export default _default;
