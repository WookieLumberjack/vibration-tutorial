// What esbuild's loaders give an import: a stylesheet bundled beside main.js, a wasm file's URL.
declare module "*.css";
declare module "*.wasm" {
  const url: string;
  export default url;
}
