import { defineConfig, type HeadConfig } from 'vitepress'
import { tabsMarkdownPlugin } from 'vitepress-plugin-tabs'
import path from 'path'
import { stanLanguage } from './stan-language.ts'

const baseTemp = {
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',// TODO: replace this in makedocs!
}

// Empty for standalone builds; deployment writes the shared list at this URL.
const versionsJs = 'REPLACE_ME_DOCUMENTER_VITEPRESS_VERSIONS_JS'
const versionsHead: HeadConfig[] = versionsJs ? [['script', { src: versionsJs }]] : []

const navTemp = {
  nav: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
}

const nav = [
  ...navTemp.nav,
  {
    component: 'VersionPicker'
  }
]

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',// TODO: replace this in makedocs!
  title: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  description: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  lastUpdated: true,
  cleanUrls: true,
  outDir: 'REPLACE_ME_DOCUMENTER_VITEPRESS', // This is required for MarkdownVitepress to work correctly...
  head: [
    ['link', { rel: 'icon', href: 'REPLACE_ME_DOCUMENTER_VITEPRESS_FAVICON' }],
    ...versionsHead,
    ['script', {src: `${baseTemp.base}siteinfo.js`}],
    // Copied from the pinned AlgebraOfVega package by make.jl.
    ['script', {src: `${baseTemp.base}vendor/vega.min.js`}],
    ['script', {src: `${baseTemp.base}vendor/vega-lite.min.js`}],
    ['script', {src: `${baseTemp.base}vendor/vega-embed.min.js`}],
    ['script', {src: `${baseTemp.base}vendor/aov-runtime.js`}],
    ['link', {rel: 'stylesheet', href: `${baseTemp.base}vendor/aov.css`}],
  ],

  markdown: {
    math: true,
    // Documenter's explicit heading and API anchors are case-sensitive.
    anchor: { slugify: (anchor) => anchor },
    config(md) {
      md.use(tabsMarkdownPlugin);
    },
    theme: {
      light: "github-light",
      dark: "github-dark"
    },
    languages: [stanLanguage],
  },
  vite: {
    define: {
      __DEPLOY_ABSPATH__: JSON.stringify('REPLACE_ME_DOCUMENTER_VITEPRESS_DEPLOY_ABSPATH'),
    },
    server: {
      // Bind to all interfaces so the dev server is reachable from
      // other devices on the local network.
      host: true,

    },
    resolve: {
      alias: {
        '@': path.resolve(import.meta.dirname, '../components')
      }
    },
  },
  themeConfig: {
    outline: 'deep',
    logo: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    search: {
      provider: 'local',
      options: {
        detailedView: true
      }
    },
    nav,
    sidebar: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    editLink: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    socialLinks: [
      { icon: 'github', link: 'REPLACE_ME_DOCUMENTER_VITEPRESS' }
    ],
    footer: {
      message: 'Made with <a href="https://luxdl.github.io/DocumenterVitepress.jl/dev/" target="_blank"><strong>DocumenterVitepress.jl</strong></a><br>',
      copyright: `© Copyright ${new Date().getUTCFullYear()}.`
    }
  }
})
