import index from './api-index.json';
import { ui, words } from './i18n';

export const moduleFilters = {
  all: ui.all,
  core: words('Core', '核心', 'コア'),
  cpu: words('CPU', 'CPU', 'CPU'),
  autograd: words('Autograd', '自动微分', '自動微分'),
  graph: words('Graph', '计算图', '計算グラフ'),
  models: words('Models', '模型', 'モデル'),
};
export type ModuleFilter = keyof typeof moduleFilters;
export const moduleIds = Object.keys(moduleFilters) as ModuleFilter[];

const featured = ['Tensor', 'Layout', 'cpu::Cpu', 'autograd::Builder', 'graph::Builder', 'cpu::Tape', 'cpu::CenteredStft', 'cpu::Istft', 'Shared'];
const featuredOrder = new Map(featured.map((path, i) => [path, i]));

const symbols = index.map(raw => ({
  ...raw,
  path: raw.module ? raw.module + '::' + raw.name : raw.name,
  group: raw.module.split('::')[0] || 'core',
})).sort((a, b) =>
  (featuredOrder.get(a.path) ?? featured.length) - (featuredOrder.get(b.path) ?? featured.length) ||
  a.path.localeCompare(b.path));

export const symbolCount = symbols.length;
export type ApiSymbol = typeof symbols[number];
export type ApiMethod = ApiSymbol['methods'][number];

export interface ApiHit {
  symbol: ApiSymbol;
  method?: ApiMethod;
}

// Qualified lookups match complete path segments, including a type's method.
function matchRank(term: string, name: string, path: string, signature: string): number {
  const short = name.toLowerCase();
  const full = path.toLowerCase();
  if (full === term || short === term) return 0;
  if (full.endsWith('::' + term)) return 1;
  if (short.startsWith(term) || full.startsWith(term)) return 2;
  if (short.includes(term) || full.includes('::' + term)) return 3;
  return signature.toLowerCase().includes(term) ? 4 : Infinity;
}

export function searchApi(query: string, group: ModuleFilter): ApiHit[] {
  const term = query.trim().toLowerCase().replace(/^fast_audio::/, '');
  const scoped = group === 'all' ? symbols : symbols.filter(item => item.group === group);
  if (!term) return scoped.map(symbol => ({ symbol }));

  const hits: (ApiHit & { rank: number })[] = [];
  for (const symbol of scoped) {
    const rank = matchRank(term, symbol.name, symbol.path, symbol.decl);
    if (rank < Infinity) hits.push({ symbol, rank });

    for (const method of symbol.methods) {
      // Include the owner when the query contains a Rust path separator.
      const path = term.includes('::') ? symbol.path + '::' + method.name : method.name;
      const rank = matchRank(term, method.name, path, method.signature);
      if (rank < Infinity) hits.push({ symbol, method, rank });
    }
  }
  return hits.sort((a, b) => a.rank - b.rank);
}
