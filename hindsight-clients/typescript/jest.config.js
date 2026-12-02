module.exports = {
  preset: "ts-jest",
  testEnvironment: "node",
  testMatch: ["**/tests/**/*.test.ts"],
  moduleFileExtensions: ["ts", "tsx", "js", "jsx", "json", "node"],
  transform: {
    "^.+\\.tsx?$": "ts-jest",
  },
  // 900s: CI's shared inference endpoint answers HTTP 429 under load, and the server's LLM
  // retries (14, backoff from 2s capped at 60s) can spend ~10 min on one call (#6391, #7120).
  // Was 300s with 8 retries, which still ran out. Same budget as the Python client tests.
  testTimeout: 900000,
};
