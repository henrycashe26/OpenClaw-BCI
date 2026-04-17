// Ambient declaration for the `openclaw` peer dependency. The real
// runtime is supplied by the host; neither that nor the CI stub ships
// a .d.ts, so we declare the surface we use here to keep `tsc` happy.

declare module "openclaw" {
  export interface OpenClawApi {
    on(event: string, handler: (...args: any[]) => any): void;
    registerTool(
      name: string,
      tool: {
        description: string;
        parameters: Record<string, unknown>;
        execute: (
          ...args: any[]
        ) => Promise<{ result: string }> | { result: string };
      },
    ): void;
  }

  export interface PluginEntry {
    name: string;
    register(api: OpenClawApi): void;
  }

  export function definePluginEntry(entry: PluginEntry): PluginEntry;
}
