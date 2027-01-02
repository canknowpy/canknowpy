import { Embeddings, EmbeddingsParams } from '@langchain/core/embeddings';

// Voyage AI's embeddings API, called directly. LangChain's VoyageEmbeddings
// ships in @langchain/mongodb (MongoDB bought Voyage AI), which would bring
// the whole MongoDB driver along for one HTTP call. This does what that
// class did: the same endpoint, batches of 8, and a baseUrl that includes
// the version, so saved configs keep working unchanged.

export const VOYAGE_DEFAULT_BASE_URL = 'https://api.voyageai.com/v1';

const BATCH_SIZE = 8;

export interface VoyageEmbeddingsFields extends EmbeddingsParams {
  apiKey: string;
  model: string;
  // Up to and including the version, e.g. https://api.voyageai.com/v1
  baseUrl?: string;
}

interface VoyageEmbeddingsResponse {
  data: { embedding: number[]; index: number }[];
}

export class VoyageEmbeddings extends Embeddings {
  private readonly apiKey: string;
  private readonly model: string;
  private readonly url: string;

  constructor(fields: VoyageEmbeddingsFields) {
    super(fields);
    if (!fields.apiKey) {
      throw new Error('Voyage AI API key not found');
    }
    this.apiKey = fields.apiKey;
    this.model = fields.model;
    this.url = `${fields.baseUrl ?? VOYAGE_DEFAULT_BASE_URL}/embeddings`;
  }

  async embedDocuments(texts: string[]): Promise<number[][]> {
    const batches: string[][] = [];
    for (let i = 0; i < texts.length; i += BATCH_SIZE) {
      batches.push(texts.slice(i, i + BATCH_SIZE));
    }
    const responses = await Promise.all(
      batches.map((batch) => this.request(batch)),
    );
    return responses.flatMap((vectors) => vectors);
  }

  async embedQuery(text: string): Promise<number[]> {
    const [vector] = await this.request(text);
    return vector;
  }

  // One call, retried by LangChain's AsyncCaller like every other provider.
  // Returns the vectors in input order.
  private request(input: string | string[]): Promise<number[][]> {
    return this.caller.call(async () => {
      const response = await fetch(this.url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${this.apiKey}`,
        },
        body: JSON.stringify({ model: this.model, input }),
      });

      let body: unknown = null;
      try {
        body = await response.json();
      } catch {
        // Left null: the status line below still says what went wrong
      }

      if (!response.ok) {
        const error = new Error(
          `Voyage AI API error (HTTP ${response.status}): ${errorMessage(body)}`,
        ) as Error & { status: number };
        error.status = response.status;
        throw error;
      }

      const { data } = body as VoyageEmbeddingsResponse;
      return [...data]
        .sort((a, b) => a.index - b.index)
        .map((item) => item.embedding);
    });
  }
}

function errorMessage(body: unknown): string {
  if (typeof body === 'object' && body !== null) {
    const { detail, error } = body as {
      detail?: unknown;
      error?: { message?: unknown };
    };
    if (typeof detail === 'string') return detail;
    if (typeof error?.message === 'string') return error.message;
    return JSON.stringify(body);
  }
  return `Unknown error: ${String(body)}`;
}
