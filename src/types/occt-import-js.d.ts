declare module 'occt-import-js' {
  export interface OcctAttributeArray {
    array: ArrayLike<number>;
  }

  export interface OcctMesh {
    name?: string;
    color?: [number, number, number];
    attributes?: {
      position?: OcctAttributeArray;
      normal?: OcctAttributeArray;
    };
    index?: OcctAttributeArray;
  }

  export interface OcctReadResult {
    success: boolean;
    meshes?: OcctMesh[];
  }

  export interface OcctInstance {
    ReadStepFile(content: Uint8Array, params: Record<string, unknown> | null): OcctReadResult;
  }

  export interface OcctModuleOptions {
    locateFile?: (path: string, prefix?: string) => string;
  }

  export default function occtimportjs(options?: OcctModuleOptions): Promise<OcctInstance>;
}
