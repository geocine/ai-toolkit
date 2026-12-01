// Shim for ui/src/utils/readKey.ts: the studio builds no /api/img URLs from
// upstream helpers, so there is no read key to append.
export const setReadKey = (_key: string) => {};
export const withReadKey = (url: string) => url;
