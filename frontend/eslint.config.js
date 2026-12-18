// ESLint flat config (same rules as the old .eslintrc.cjs).
import js from '@eslint/js'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import globals from 'globals'
import tseslint from 'typescript-eslint'

export default tseslint.config(
  { ignores: ['dist', 'node_modules', '*.config.js', '*.config.ts'] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ['**/*.{ts,tsx}'],
    languageOptions: {
      ecmaVersion: 'latest',
      sourceType: 'module',
      globals: globals.browser,
      // Type information: required by `@typescript-eslint/no-deprecated`.
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    plugins: {
      'react-hooks': reactHooks,
      'react-refresh': reactRefresh,
    },
    rules: {
      // The two rules of the old config (react-hooks 5 `recommended`). The React
      // Compiler rules in version 7 of the plugin are deliberately not enabled.
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'warn',
      'react-refresh/only-export-components': ['warn', { allowConstantExport: true }],
      '@typescript-eslint/no-unused-vars': ['error', { argsIgnorePattern: '^_' }],
      '@typescript-eslint/no-explicit-any': 'warn',
      // Deprecated APIs (`@deprecated` JSDoc; React, libraries, DOM).
      '@typescript-eslint/no-deprecated': 'error',
      // Turkish UI: hardcoded strings are forbidden (Section 14.1) - use t().
      'no-restricted-syntax': [
        'warn',
        {
          selector: 'JSXText[value=/[a-zA-ZçğıöşüÇĞİÖŞÜ]{4,}/]',
          message: 'Take UI text from the translation file with t() (i18n).',
        },
      ],
    },
  },
  {
    // These files deliberately export helper functions besides components.
    files: [
      'src/components/ui/**',
      'src/components/charts/**',
      'src/components/domain/ConfigForm.tsx',
    ],
    rules: { 'react-refresh/only-export-components': 'off' },
  },
  {
    // Test files are not shown to the user; fixed strings here are
    // test data, not translation keys.
    files: ['**/*.test.tsx', '**/*.test.ts', 'src/test/**'],
    rules: { 'no-restricted-syntax': 'off' },
  },
)
