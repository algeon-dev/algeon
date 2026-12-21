// Runs after `docusaurus build` and checks what onBrokenLinks cannot see:
//
// - Each page's URL is its path under docs/, and the last URL segment is the
//   page's sidebar name. `index` and `overview` are section pages, served at
//   their folder's URL. Function pages under udtfs/ are named by SQL function.
// - Every https://algeon.dev link and website/docs path written in a tracked
//   file of the repository names an existing page and heading.
// - Every redirect in static/_redirects leaves a retired URL for a live page.
import {execFileSync} from 'node:child_process';
import {existsSync, readFileSync} from 'node:fs';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';

const website = dirname(dirname(fileURLToPath(import.meta.url)));
const root = dirname(website);
const errors = [];

const slugify = text =>
  text.toLowerCase().replace(/&/g, ' and ').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

const html = new Map();
function page(url) {
  const path = url.replace(/\/+$/, '');
  if (!html.has(path)) {
    const file = join(website, 'build', path, 'index.html');
    html.set(path, existsSync(file) ? readFileSync(file, 'utf8') : null);
  }
  return html.get(path);
}

function hasHeading(content, id) {
  const quoted = id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`\\sid=(?:"${quoted}"|${quoted}(?=[\\s>]))`).test(content);
}

const tracked = execFileSync('git', ['ls-files', '-z', '--cached', '--others', '--exclude-standard'], {cwd: root, encoding: 'utf8', maxBuffer: 1 << 26})
  .split('\0')
  .filter(file => file && existsSync(join(root, file)));

const docs = new Map();
for (const file of tracked) {
  const match = file.match(/^website\/docs\/(.+)\.mdx?$/);
  if (!match || match[1].split('/').some(part => part.startsWith('_'))) continue;
  const source = readFileSync(join(root, file), 'utf8');
  const frontMatter = source.match(/^---\n([\s\S]*?)\n---/)?.[1] ?? '';
  const field = key =>
    frontMatter.match(new RegExp(`^${key}: *(.+)$`, 'm'))?.[1].replace(/^(['"])(.*)\1$/, '$2');
  const parts = match[1].split('/');
  const segment = parts.at(-1);
  const section = /^(index|overview)$/.test(segment);
  const udtf = parts.indexOf('udtfs');
  let url = `/${(section ? parts.slice(0, -1) : parts).join('/')}`;
  if (udtf !== -1 && !section) url = `/${[...parts.slice(0, udtf + 1), segment].join('/')}`;
  if (match[1] === 'intro') url = '/';
  docs.set(file, url);

  const declared = field('slug');
  if (declared && declared !== url) {
    errors.push(`${file}: slug ${declared} differs from ${url}; rename the file instead`);
  }
  if (page(url) === null) errors.push(`${file}: the build has no page at ${url}`);
  if (section || udtf !== -1 || url === '/') continue;

  const title = field('title') ?? source.match(/^# (.+)$/m)?.[1] ?? '';
  const name = field('sidebar_label') ?? title;
  const accepted = [slugify(name)];
  // `build/from-source` reads as "Build from Source".
  if (slugify(name).startsWith(`${parts.at(-2)}-`)) accepted.push(slugify(name).slice(parts.at(-2).length + 1));
  if (!accepted.includes(segment)) {
    errors.push(`${file}: named "${name}" in the sidebar, but its URL ends in ${segment}`);
  }
  if (!title.includes(name)) errors.push(`${file}: title "${title}" does not contain the sidebar name "${name}"`);
}

function checkTarget(where, link, url, fragment) {
  const content = page(url);
  if (content === null) {
    // Static files such as images are served from build/ under their own path.
    if (!existsSync(join(website, 'build', url)) || url.endsWith('/')) errors.push(`${where}: no page at ${link}`);
  } else if (fragment && !hasHeading(content, fragment)) {
    errors.push(`${where}: no heading #${fragment} at ${link}`);
  }
}

let links = 0;
const LINK = /https:\/\/algeon\.dev(\/[\w./-]*)?(?:#([\w-]+))?/g;
const PATH = /website\/docs\/[\w./-]+?\.mdx?(?![\w-])(?:#([\w-]+))?/g;
for (const file of tracked) {
  // The policy-script tests build scratch checkouts with invented page names.
  if (/^website\/(static|package-lock)|^scripts\/ci\/tests\/|^Cargo\.lock$/.test(file)) continue;
  let text;
  try {
    text = readFileSync(join(root, file), 'utf8');
  } catch {
    continue; // Submodule directories.
  }
  if (!text.includes('algeon.dev') && !text.includes('website/docs/')) continue;
  text.split('\n').forEach((line, index) => {
    const where = `${file}:${index + 1}`;
    for (const [link, path = '/', fragment] of line.matchAll(LINK)) {
      links += 1;
      checkTarget(where, link, path.replace(/\.+$/, ''), fragment);
    }
    for (const [link, fragment] of line.matchAll(PATH)) {
      links += 1;
      const target = link.split('#')[0];
      if (!existsSync(join(root, target))) errors.push(`${where}: no file ${target}`);
      else if (fragment && docs.has(target)) checkTarget(where, link, docs.get(target), fragment);
    }
  });
}

for (const line of readFileSync(join(website, 'static', '_redirects'), 'utf8').split('\n')) {
  if (!line.trim() || line.startsWith('#')) continue;
  const [from, to] = line.split(/\s+/);
  if (page(from) !== null) errors.push(`static/_redirects: ${from} is a live page`);
  if (page(to) === null) errors.push(`static/_redirects: no page at ${to}`);
}

if (errors.length > 0) {
  console.error(errors.join('\n'));
  process.exit(1);
}
console.log(`Page URLs: ${docs.size} pages match their names, ${links} repository links resolve.`);
