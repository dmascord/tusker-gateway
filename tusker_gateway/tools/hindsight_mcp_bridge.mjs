#!/usr/bin/env node
/**
 * stdio MCP bridge exposing the shared Hindsight bank through the Tusker gateway.
 *
 * Why a bridge instead of pointing OpenCode straight at Hindsight's own /mcp:
 *
 *   - Hindsight's /mcp endpoint has no authentication. Anyone who can reach it
 *     can read and write every bank (verified 2026-11-30: tools/list and
 *     list_banks both succeed with no Authorization header). The agent pod must
 *     not depend on it.
 *   - The gateway proxies the Hindsight REST API at
 *     /v1/default/banks/{bank}/... and enforces the caller's identity: scopes
 *     (memory:read / memory:write) and the per-identity bank allowlist. A
 *     request for a bank outside the allowlist is refused with 403.
 *   - The pod has no route to hindsight: the hindsight namespace admits only
 *     app=tusker-gateway from the hermes namespace (NetworkPolicy
 *     hindsight-api-from-gateway).
 *
 * So the bridge speaks MCP on stdio (what OpenCode expects) and REST on the
 * gateway (what is actually authenticated). It is deliberately small: the
 * memory verbs an agent needs, each mapped to one upstream REST call.
 *
 * Environment:
 *   TUSKER_GATEWAY_API_KEY  required; bearer for the gateway
 *   HINDSIGHT_API_URL       gateway base URL (default https://ai.tusker.net.au)
 *   HINDSIGHT_BANK_ID       bank name (default shared-code)
 *   HINDSIGHT_MCP_HARNESS   harness label stamped on writes
 */

const PROTOCOL_VERSION = "2025-03-26";
const SERVER_NAME = "hindsight";
const SERVER_VERSION = "1.0.0";

const GATEWAY_URL = (process.env.HINDSIGHT_API_URL || "https://ai.tusker.net.au").replace(/\/+$/, "");
const BANK = process.env.HINDSIGHT_BANK_ID || "shared-code";
const API_KEY = process.env.TUSKER_GATEWAY_API_KEY || "";
const HARNESS = process.env.HINDSIGHT_MCP_HARNESS || "sillage";
const TIMEOUT_MS = Number(process.env.HINDSIGHT_MCP_TIMEOUT || 30) * 1000;
// Cloudflare's bot protection refuses the default undici user-agent (error
// 1010), so the bridge identifies itself.
const USER_AGENT = "tusker-sillage-hindsight-bridge/1.0";

function bankUrl(suffix) {
  return `${GATEWAY_URL}/v1/default/banks/${encodeURIComponent(BANK)}${suffix}`;
}

async function request(method, suffix, body) {
  const headers = { Accept: "application/json", "User-Agent": USER_AGENT };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (API_KEY) headers.Authorization = `Bearer ${API_KEY}`;
  const init = { method, headers, signal: AbortSignal.timeout(TIMEOUT_MS) };
  if (body !== undefined) init.body = JSON.stringify(body);
  const res = await fetch(bankUrl(suffix), init);
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`gateway memory call failed (${res.status}): ${text.slice(0, 400)}`);
  }
  if (!text.trim()) return {};
  try {
    return JSON.parse(text);
  } catch {
    return { text };
  }
}

const TOOLS = [
  {
    name: "hindsight_recall",
    description:
      "Search the shared Hindsight memory bank for facts, decisions and past " +
      "experience. Use before substantial work to ground yourself in what was " +
      "already learned.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "What to look for." },
        budget: {
          type: "string",
          enum: ["low", "medium", "high"],
          description: "How much context to return. Default low.",
        },
      },
      required: ["query"],
    },
  },
  {
    name: "hindsight_reflect",
    description:
      "Ask the shared memory bank to synthesise an answer from what it knows, " +
      "including the reasoning behind it. Slower than recall.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "The question." },
        budget: {
          type: "string",
          enum: ["low", "medium", "high"],
          description: "How deeply to reason. Default low.",
        },
      },
      required: ["query"],
    },
  },
  {
    name: "hindsight_retain",
    description:
      "Save a durable fact to the shared memory bank: a decision, a " +
      "convention, a pitfall. Do not save credentials, tokens or personal data.",
    inputSchema: {
      type: "object",
      properties: {
        content: { type: "string", description: "The fact to keep." },
        metadata: { type: "object", description: "Optional structured metadata." },
      },
      required: ["content"],
    },
  },
  {
    name: "hindsight_list",
    description: "List recent memories in the shared bank.",
    inputSchema: {
      type: "object",
      properties: {
        limit: { type: "integer", description: "How many to return." },
      },
    },
  },
];

async function callTool(name, args) {
  if (name === "hindsight_recall") {
    const result = await request("POST", "/memories/recall", {
      query: args.query || "",
      budget: args.budget || "low",
    });
    const results = Array.isArray(result) ? result : result.results || [];
    if (!Array.isArray(results)) return results;
    return results.map((item) =>
      item && typeof item === "object"
        ? { text: item.text || "", score: item.score }
        : { text: String(item) },
    );
  }

  if (name === "hindsight_reflect") {
    const result = await request("POST", "/reflect", {
      query: args.query || "",
      budget: args.budget || "low",
    });
    return result && typeof result === "object" ? result.text || result : result;
  }

  if (name === "hindsight_retain") {
    const content = String(args.content || "").trim();
    if (!content) throw new Error("content is required");
    const metadata =
      args.metadata && typeof args.metadata === "object" ? { ...args.metadata } : {};
    metadata.harness = metadata.harness || HARNESS;
    metadata.memory_scope = metadata.memory_scope || "shared";
    return request("POST", "/memories", { items: [{ content, metadata }] });
  }

  if (name === "hindsight_list") {
    const limit = Number(args.limit);
    const suffix = Number.isInteger(limit) && limit > 0 ? `/memories/list?limit=${limit}` : "/memories/list";
    const result = await request("GET", suffix);
    return result && typeof result === "object" ? result.items || result : result;
  }

  throw new Error(`unknown tool: ${name}`);
}

function send(payload) {
  process.stdout.write(JSON.stringify(payload) + "\n");
}

function sendResult(id, result) {
  send({ jsonrpc: "2.0", id, result });
}

function sendError(id, message) {
  send({ jsonrpc: "2.0", id, error: { code: -32603, message: String(message) } });
}

async function handle(message) {
  const method = message.method;
  const id = message.id;
  const params = message.params || {};

  if (method === "initialize") {
    sendResult(id, {
      protocolVersion: PROTOCOL_VERSION,
      capabilities: { tools: {} },
      serverInfo: { name: SERVER_NAME, version: SERVER_VERSION },
    });
    return;
  }
  if (method === "notifications/initialized" || method === "initialized") return;
  if (method === "tools/list") {
    sendResult(id, { tools: TOOLS });
    return;
  }
  if (method === "tools/call") {
    const name = String(params.name || "");
    const args = params.arguments && typeof params.arguments === "object" ? params.arguments : {};
    try {
      const value = await callTool(name, args);
      const text = typeof value === "string" ? value : JSON.stringify(value, null, 1);
      sendResult(id, { content: [{ type: "text", text }], isError: false });
    } catch (err) {
      sendError(id, err && err.message ? err.message : String(err));
    }
    return;
  }
  if (method === "ping") {
    sendResult(id, {});
    return;
  }
  if (id !== undefined && id !== null) sendError(id, `method not found: ${method}`);
}

let buffer = "";
let pending = 0;
let ended = false;

function track(promise) {
  pending += 1;
  promise.finally(() => {
    pending -= 1;
    if (ended && pending === 0) process.exit(0);
  });
}

process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buffer += chunk;
  let index;
  while ((index = buffer.indexOf("\n")) >= 0) {
    const line = buffer.slice(0, index).trim();
    buffer = buffer.slice(index + 1);
    if (!line) continue;
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      continue;
    }
    if (!message || typeof message !== "object") continue;
    track(
      handle(message).catch((err) => {
        if (message.id !== undefined && message.id !== null) {
          sendError(message.id, err && err.message ? err.message : String(err));
        }
      }),
    );
  }
});
// Exit only once every in-flight call has answered: a tool call takes longer
// than the stdin stream, and exiting on EOF would drop its response.
process.stdin.on("end", () => {
  ended = true;
  if (pending === 0) process.exit(0);
});
