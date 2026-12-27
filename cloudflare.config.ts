import { defineConfig } from "cf/config";

export default defineConfig({
  worker: {
    name: "gemma-neurons",
    compatibilityDate: "2026-12-01",
    domains: ["neurons.11123334.xyz"],
  },
});
