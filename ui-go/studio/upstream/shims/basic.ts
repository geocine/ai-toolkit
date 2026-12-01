// Shim for ui/src/helpers/basic.ts. Upstream asks the Next server's platform
// (`process.platform`), which a browser does not have. The studio trains on
// rented Linux GPU servers, never on a Mac, so the answer is fixed: no
// `device: 'mps'`, and layer offloading stays available.
export const isMac = () => false;
