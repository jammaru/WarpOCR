export interface ModelStore {
  get(key: string): Promise<Uint8Array | null>;
  set(key: string, bytes: Uint8Array): Promise<void>;
}

/**
 * OPFS-backed persistent model store (works in Workers via SyncAccessHandle
 * or on main thread via createWritable, zero external dependencies).
 */
export class OpfsModelStore implements ModelStore {
  readonly #dirName: string;

  constructor(dirName = 'warpocr-models') {
    this.#dirName = dirName;
  }

  async #getDir(): Promise<FileSystemDirectoryHandle | null> {
    if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) return null;
    try {
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle(this.#dirName, { create: true });
    } catch {
      return null;
    }
  }

  async get(key: string): Promise<Uint8Array | null> {
    const dir = await this.#getDir();
    if (!dir) return null;
    try {
      const handle = await dir.getFileHandle(key, { create: false });
      const file = await handle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      return null;
    }
  }

  async set(key: string, bytes: Uint8Array): Promise<void> {
    const dir = await this.#getDir();
    if (!dir) return;
    try {
      const handle = await dir.getFileHandle(key, { create: true });
      const withSync = handle as FileSystemFileHandle & {
        createSyncAccessHandle?: () => Promise<{
          truncate(size: number): void;
          write(buf: BufferSource, opts?: { at?: number }): number;
          flush(): void;
          close(): void;
        }>;
      };
      if (typeof withSync.createSyncAccessHandle === 'function') {
        const access = await withSync.createSyncAccessHandle();
        try {
          access.truncate(0);
          access.write(bytes, { at: 0 });
          access.flush();
        } finally {
          access.close();
        }
        return;
      }
      const writable = await handle.createWritable();
      await writable.write(new Uint8Array(bytes));
      await writable.close();
    } catch {
      // Best-effort cache write; inference still succeeds without OPFS quota
    }
  }
}
