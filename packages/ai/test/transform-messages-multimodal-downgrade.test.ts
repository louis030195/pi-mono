import { describe, expect, it } from "vitest";
import { transformMessages } from "../src/providers/transform-messages.ts";
import type { ImageContent, Message, Model, TextContent } from "../src/types.ts";

// Media (video/audio) rides as ImageContent + mimeType. A model can support image
// but NOT video/audio (Claude, Gemini, GPT-4o) — providers without a content filter
// (anthropic, google, bedrock, mistral, cloudflare) would 400 on a video/* media_type
// inside an image block. transformMessages must downgrade unsupported modalities to a
// text placeholder per-block, regardless of image capability.
function modelWithInput(input: ("text" | "image" | "video" | "audio")[]): Model<"anthropic-messages"> {
	return {
		id: "test-model",
		name: "Test Model",
		api: "anthropic-messages",
		provider: "anthropic",
		baseUrl: "https://api.anthropic.com",
		reasoning: false,
		input,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128000,
		maxTokens: 16000,
	};
}

function userWith(...media: string[]): Message[] {
	const content: (TextContent | ImageContent)[] = [{ type: "text", text: "what is this?" }];
	for (const mimeType of media) {
		content.push({ type: "image", data: "ZmFrZQ==", mimeType });
	}
	return [{ role: "user", content, timestamp: 0 }];
}

function blocks(messages: Message[]): Array<{ type: string; mimeType?: string }> {
	return messages[0].content as Array<{ type: string; mimeType?: string }>;
}

describe("transformMessages cross-provider media downgrade", () => {
	it("downgrades video to a placeholder on an image-but-not-video model (never reaches the provider)", () => {
		const out = transformMessages(userWith("video/mp4"), modelWithInput(["text", "image"]));
		const content = blocks(out);
		expect(content.some((b) => b.type === "image")).toBe(false);
		expect(content.some((b) => b.type === "text")).toBe(true);
	});

	it("downgrades audio the same way", () => {
		const out = transformMessages(userWith("audio/wav"), modelWithInput(["text", "image"]));
		expect(blocks(out).some((b) => b.type === "image")).toBe(false);
	});

	it("keeps a real image on an image-capable model", () => {
		const out = transformMessages(userWith("image/png"), modelWithInput(["text", "image"]));
		expect(blocks(out).some((b) => b.type === "image" && b.mimeType === "image/png")).toBe(true);
	});

	it("keeps video on a video-capable model and drops the image it can't take", () => {
		const out = transformMessages(userWith("video/mp4", "image/png"), modelWithInput(["text", "video"]));
		const content = blocks(out);
		expect(content.some((b) => b.type === "image" && b.mimeType === "video/mp4")).toBe(true);
		expect(content.some((b) => b.type === "image" && b.mimeType === "image/png")).toBe(false);
	});
});
