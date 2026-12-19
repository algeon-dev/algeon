import React, {useState} from 'react';
import Link from '@docusaurus/Link';
import {useDocsVersion, useDocsVersionCandidates} from '@docusaurus/plugin-content-docs/client';
import styles from './styles.module.css';

const providers = [
  {name: 'cuGraph', label: 'Graph', title: 'Graph analysis'},
  {name: 'cuVS', label: 'Vector', title: 'Vector analysis'},
  {name: 'cuML', label: 'ML', title: 'Machine learning'},
];

function normalize(text: string) {
  return text.toLowerCase().replace(/[\s_-]+/g, '');
}

export default function AlgorithmCatalog() {
  const {docs} = useDocsVersion();
  const [version] = useDocsVersionCandidates();
  const [provider, setProvider] = useState('');
  const [query, setQuery] = useState('');
  const term = normalize(query);
  const groups = providers.map(({name, label, title}) => {
    const prefix = name.toLowerCase();
    const functions = version.docs
      .filter(({id}) => id.startsWith(`${prefix}/udtfs/`) && !id.endsWith('/index'))
      .map(({id, path}) => ({path, title: docs[id].title, sql: id.slice(id.lastIndexOf('/') + 1)}))
      .filter((item) => normalize(item.title).includes(term) || normalize(item.sql).includes(term))
      .sort((first, second) => first.title.localeCompare(second.title, 'en'));
    return {name, label, title, functions};
  });
  const total = groups.reduce((sum, group) => sum + group.functions.length, 0);
  const filters = [
    {name: '', label: 'All', count: total},
    ...groups.map(({name, label, functions}) => ({name, label, count: functions.length})),
  ];
  const active = groups.find((group) => group.name === provider);
  const count = active ? active.functions.length : total;
  const visible = (active ? [active] : groups).filter((group) => group.functions.length);

  function resetFilters() {
    setQuery('');
    setProvider('');
  }

  return (
    <div className={styles.catalog}>
      <div className={styles.toolbar}>
        <input
          type="search"
          aria-label="Search by algorithm or SQL function name"
          placeholder="Algorithm or SQL function"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <div className={styles.filters} role="group" aria-label="Filter by algorithm type">
          {filters.map(({name, label, count}) => (
            <button
              key={label}
              type="button"
              aria-pressed={provider === name}
              onClick={() => setProvider(name)}>
              {label} <span>{count}</span>
            </button>
          ))}
        </div>
      </div>
      <div role="status" className={styles.status}>
        {count} {count === 1 ? 'result' : 'results'}
      </div>
      {!count && (
        <p>No matching algorithms. <button type="button" onClick={resetFilters}>Reset filters</button></p>
      )}
      {visible.map(({name, title, functions}) => (
        <section key={name}>
          <h2>{title} <span>{name}</span></h2>
          <ul className={styles.list}>
            {functions.map((item) => (
              <li key={item.sql}>
                <Link to={item.path}>
                  {item.title}
                  <code>{item.sql}</code>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
