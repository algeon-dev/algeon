#!/usr/bin/env node
// Render captured cuML catalog descriptors without contacting a server.
// Refresh specs with website/scripts/capture-gpu-function-specs.sh first.
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  assertRenderableOptions,
  assertRenderableOutputFields,
  cell,
  code,
  densePresentation,
  formatFunctionQuickstartSql,
  loadProviderSpecs,
  narrativeExampleImport,
  narrativePartialImport,
  prose,
  renderDenseArguments,
  renderDenseOutputSchema,
  renderFunctionPage,
  renderDenseInputs,
  table,
  write,
} from './gpu-docs-common.mjs';

const WEBSITE = join(dirname(fileURLToPath(import.meta.url)), '..');
const SPEC_DIR = join(WEBSITE, 'gpu-function-specs', 'cuml');
const DOCS_DIR = join(WEBSITE, 'docs', 'cuml');
const UDTFS_DIR = join(DOCS_DIR, 'udtfs');
const OFFICIAL_DOCS_ROOT = 'https://docs.nvidia.com/cuml/latest/';

const FAMILIES = {
  dimensionality_reduction: { label: 'Dimensionality Reduction', functions: ['cuml_tsvd'] },
  clustering: { label: 'Clustering', functions: ['cuml_hdbscan'] },
  manifold: { label: 'Manifold Embedding', functions: ['cuml_umap'] },
  classification: { label: 'Classification', functions: ['cuml_logistic_regression', 'cuml_random_forest_classifier'] },
  regression: { label: 'Regression', functions: ['cuml_random_forest_regressor'] },
  inference: { label: 'Inference', functions: ['cuml_forest_predict'] },
};
const FUNCTIONS = {
  cuml_tsvd: {
    purpose: 'Reduce the number of features with truncated singular value decomposition.',
    officialApi: 'Python API',
    officialPath: 'api/generated/cuml.decomposition.TruncatedSVD/',
  },
  cuml_hdbscan: {
    purpose: 'Find dense groups of rows and return a cluster label and membership probability for each row.',
    officialApi: 'Python API',
    officialPath: 'api/generated/cuml.cluster.hdbscan.HDBSCAN/',
  },
  cuml_umap: {
    purpose: 'Map high-dimensional rows into fewer dimensions while preserving local neighborhoods.',
    officialApi: 'Python API',
    officialPath: 'api/generated/cuml.manifold.UMAP/',
  },
  cuml_logistic_regression: {
    purpose: 'Train a classifier on labeled rows and predict the class of each new row.',
    officialApi: 'Python API',
    officialPath: 'api/generated/cuml.linear_model.LogisticRegression/',
  },
  cuml_random_forest_classifier: {
    purpose: 'Train a forest of decision trees and predict a class and probability for each new row.',
    officialApi: 'Python API',
    officialPath: 'api/generated/cuml.ensemble.RandomForestClassifier/',
  },
  cuml_random_forest_regressor: {
    purpose: 'Train a forest of decision trees and predict a numeric value for each new row.',
    officialApi: 'Python API',
    officialPath: 'api/generated/cuml.ensemble.RandomForestRegressor/',
  },
  cuml_forest_predict: {
    officialApi: 'nvForest',
    officialUrl: 'https://docs.nvidia.com/nvforest/latest/',
  },
};

function officialRefUrl(documentation) {
  return documentation.officialUrl || `${OFFICIAL_DOCS_ROOT}${documentation.officialPath}`;
}

function loadSpecs() {
  return loadProviderSpecs({
    specDir: SPEC_DIR,
    provider: 'cuml',
    namePattern: /^cuml_[a-z0-9_]+$/,
    validate(file, spec) {
      const family = Object.entries(FAMILIES).find(([, entry]) => entry.functions.includes(spec.function_name));
      if (!family || !Object.hasOwn(FUNCTIONS, spec.function_name)) {
        throw new Error(`${file}: unclassified cuML descriptor`);
      }
      spec.family = family[0];
      const wideSeed = spec.function_name === 'cuml_umap' ? 'random_state' :
        spec.function_name.startsWith('cuml_random_forest_') ? 'seed' : null;
      if (wideSeed) {
        // JSON.parse rounds u64::MAX; retain the captured schema's exact integer for documentation.
        const match = spec.options_schema_json.match(new RegExp(`"${wideSeed}":\\{[^}]*"maximum":([0-9]+)`));
        if (!match) throw new Error(`${file}: missing ${wideSeed} maximum`);
        spec.options_schema.properties[wideSeed].maximum = match[1];
      }
      if (!Array.isArray(spec.relation_roles) || spec.relation_roles.length === 0 ||
          spec.relation_roles.some(role => !role?.name || !role?.description ||
            !Array.isArray(role.fields?.features?.element_types) || role.fields.features.element_types.length === 0)) {
        throw new Error(`${file}: relation roles must describe dense feature elements`);
      }
      if (!Array.isArray(spec.argument_descriptions) || !Array.isArray(spec.examples) || !Array.isArray(spec.limitations) ||
          !spec.options_schema || typeof spec.options_schema !== 'object' ||
          !spec.result_schemas || !Array.isArray(spec.result_schemas.fields)) {
        throw new Error(`${file}: incomplete descriptor arrays or schemas`);
      }
      densePresentation(spec);
      assertRenderableOptions(spec);
      assertRenderableOutputFields(spec);
    },
  });
}

function renderInputs(spec) {
  const label = spec.family === 'classification' ? 'Int32' : spec.family === 'regression' ? 'Float32' : null;
  const shape = [
    'Select `id` and either ordered feature columns or one list column.',
    ...(label ? [`Include a ${label} ${code('label')} only in ${code('training')}.`] : []),
    'See [ML inputs](../ml-inputs.mdx) for nulls, precision and ordering.',
  ].join(' ');
  const types = spec.relation_roles[0].fields.features.element_types;
  return renderDenseInputs(spec, shape, types.map(element => ({ element, metrics: [] })));
}

function renderPage(spec, sidebarPosition) {
  const entry = densePresentation(spec);
  const documentation = FUNCTIONS[spec.function_name];
  return renderFunctionPage({
    generator: 'website/scripts/gen-cuml-docs.mjs',
    spec,
    title: entry.quickstart.display_name,
    slug: `/cuml/udtfs/${spec.function_name}`,
    sidebarPosition,
    purpose: documentation.purpose,
    reference: `[cuML ${documentation.officialApi}](${officialRefUrl(documentation)})`,
    quickstart: {
      prerequisite: spec.function_name === 'cuml_forest_predict'
        ? 'Register `t` and place `scorer.json` under the configured [models root](../../reference/server-configuration.mdx#models-and-forest-inference).'
        : entry.validation.call.relations.training
          ? 'Register `train` with labels and `test` with the same features in the same order.'
          : 'Register `t` with an `id` and two feature columns.',
      sql: formatFunctionQuickstartSql(entry.quickstart.sql),
    },
    inputs: renderInputs(spec),
    argumentsAndOptions: renderDenseArguments(spec),
    output: renderDenseOutputSchema(spec),
    notes: existsSync(join(DOCS_DIR, '_notes', `${spec.function_name}.mdx`))
      ? narrativePartialImport(`../_notes/${spec.function_name}.mdx`, 'Notes') : null,
    examples: existsSync(join(DOCS_DIR, '_examples', `${spec.function_name}.mdx`))
      ? narrativeExampleImport(`../_examples/${spec.function_name}.mdx`) : null,
    limits: spec.limitations.map(limitation => `- ${prose(limitation)}`).join('\n'),
  });
}

function renderCheatsheet(specs) {
  return [
    '{/* GENERATED FROM the unified GPU UDTF catalog by website/scripts/gen-cuml-docs.mjs. Do not edit by hand. */}',
    '',
    table(['UDTF', 'Family', 'Description', 'Official API'], specs.map(spec => {
      const documentation = FUNCTIONS[spec.function_name];
      return [
        `[${cell(densePresentation(spec).quickstart.display_name)}](./udtfs/${spec.function_name}.mdx)`,
        cell(FAMILIES[spec.family].label),
        cell(documentation.purpose ?? spec.summary),
        `[${cell(documentation.officialApi)}](${officialRefUrl(documentation)})`,
      ];
    })),
  ].join('\n');
}

function main() {
  const specs = loadSpecs();
  const names = new Set(specs.map(spec => spec.function_name));
  for (const family of Object.values(FAMILIES)) {
    for (const name of family.functions) {
      if (!names.has(name)) throw new Error(`missing unified descriptor for ${name}`);
    }
  }
  // The sidebar position is the cheatsheet row, so both list functions in the
  // same order.
  specs.forEach((spec, index) => {
    write(join(UDTFS_DIR, `${spec.function_name}.mdx`), renderPage(spec, index + 1));
  });
  write(join(DOCS_DIR, '_cheatsheet.mdx'), renderCheatsheet(specs));
  console.log(`Wrote ${specs.length} generated cuML UDTF pages and cheatsheet.`);
}

main();
