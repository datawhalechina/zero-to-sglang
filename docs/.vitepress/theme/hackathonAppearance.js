// Hackathon pages default to the dark theme; the rest of the site keeps the
// reader's own choice.
//
// VitePress has one site-wide appearance setting, stored in localStorage. While
// a hackathon page is open we point that setting at the hackathon's own choice
// (dark unless the reader switched it there) and remember what it was, then put
// it back on the way out. The inline script below does the same before first
// paint, so a page never flashes the wrong theme; it must stay in step with
// useHackathonAppearance.js.
//
// This file has no imports, so the site config can load it too.
export const SITE_KEY = 'vitepress-theme-appearance'
export const SAVED_KEY = 'hk-saved-appearance'
export const CHOICE_KEY = 'hk-appearance'
export const HACKATHON_PATH = /\/hackathon(\/|$)/

export const hackathonAppearanceScript = `(function(){try{
var K='${SITE_KEY}',S='${SAVED_KEY}',H='${CHOICE_KEY}',L=localStorage;
var saved=L.getItem(S);
if(${HACKATHON_PATH}.test(location.pathname)){
if(saved===null)L.setItem(S,L.getItem(K)||'auto');
L.setItem(K,L.getItem(H)||'dark');
}else if(saved!==null){L.setItem(K,saved);L.removeItem(S);}
}catch(e){}})();`
