import { NextRequest, NextResponse } from "next/server";
import { missingQueryParam } from "@/lib/i18n/api-errors";
import { sdk, lowLevelClient } from "@/lib/hindsight-client";
import { respondWithSdk } from "@/lib/sdk-response";
import { readTagFilter } from "@/lib/tag-filter-params";

export async function GET(request: NextRequest) {
  const bankId = request.nextUrl.searchParams.get("bank_id");
  if (!bankId) return missingQueryParam(request, "bank_id");

  const searchParams = request.nextUrl.searchParams;
  try {
    const response = await sdk.getObservationTree({
      client: lowLevelClient,
      path: { bank_id: bankId },
      query: {
        ...readTagFilter(searchParams),
        tag_groups: searchParams.get("tag_groups") ?? undefined,
      },
      // Forward the browser's abort: when the user leaves the tab, the build stops at the
      // dataplane instead of reading every observation of the bank for nobody (#7029).
      signal: request.signal,
    });
    return respondWithSdk(response, "Failed to get observation tree", { request });
  } catch (error) {
    // The browser hung up (tab switched); nobody is waiting for an answer.
    if (request.signal.aborted) return new NextResponse(null, { status: 499 });
    throw error;
  }
}
