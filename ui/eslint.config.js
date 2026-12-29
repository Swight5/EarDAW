import hooks from "eslint-plugin-react-hooks";
import ts from "typescript-eslint";

export default ts.config(
  { ignores: ["node_modules"] },
  ...ts.configs.recommendedTypeChecked,
  hooks.configs.flat.recommended,
  { languageOptions: { parserOptions: { projectService: { allowDefaultProject: ["eslint.config.js"] }, tsconfigRootDir: import.meta.dirname } } },
  { files: ["eslint.config.js"], ...ts.configs.disableTypeChecked },
  { files: ["**/*.{ts,tsx}"], rules: { "@typescript-eslint/no-non-null-assertion": "off", "@typescript-eslint/no-misused-promises": ["error", { checksVoidReturn: false }] } },
);
