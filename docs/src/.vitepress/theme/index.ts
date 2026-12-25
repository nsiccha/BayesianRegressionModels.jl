// .vitepress/theme/index.ts
import DefaultTheme from 'vitepress/theme'
import type { Theme as ThemeConfig } from 'vitepress'
import { onMounted } from 'vue'

import { enhanceAppWithTabs } from 'vitepress-plugin-tabs/client'
import VersionPicker from '../../components/VersionPicker.vue'

// make.jl copies both scripts here on each build: the comparison tabs from
// HTMXObjects, the figures from DocsFits.
import { setupBackendComparisons } from './backend-comparison'
import { setupVegaFigures } from './docsfits-figure'

import './style.css'

// The panes `docs/backend_comparisons.jl` writes after a `brm-comparison` fence.
const comparisons = {
  fence: 'brm-comparison',
  title: 'BRM model comparison',
  labels: {
    brm: 'BRM authoring',
    stanblocks: 'StanBlocks model',
    rkppl: 'RKPPL model',
    stan: 'Stan source',
    jax: 'JAX module',
  },
  defaultPanes: ['brm', 'stanblocks', 'rkppl', 'stan', 'jax'],
  defaultOff: ['stan', 'jax'],
}

export const Theme: ThemeConfig = {
  extends: DefaultTheme,
  setup() {
    // Tab enhancement moves SSR code blocks; wait until Vue has hydrated them.
    onMounted(() => setupBackendComparisons(comparisons))
  },
  enhanceApp({ app, router }) {
    enhanceAppWithTabs(app);
    app.component('VersionPicker', VersionPicker);
    setupVegaFigures(router);
  }
}
export default Theme
