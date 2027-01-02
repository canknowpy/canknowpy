import { VoyageEmbeddings } from './voyage-embeddings';

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('VoyageEmbeddings', () => {
  const fetchMock = jest.fn();

  beforeEach(() => {
    fetchMock.mockReset();
    global.fetch = fetchMock;
  });

  it('embeds a query with the model, key and default address', async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(200, { data: [{ embedding: [0.1, 0.2], index: 0 }] }),
    );
    const embeddings = new VoyageEmbeddings({
      apiKey: 'key',
      model: 'voyage-3',
    });

    await expect(embeddings.embedQuery('hello')).resolves.toEqual([0.1, 0.2]);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('https://api.voyageai.com/v1/embeddings');
    expect(init.headers.Authorization).toBe('Bearer key');
    expect(JSON.parse(init.body)).toEqual({
      model: 'voyage-3',
      input: 'hello',
    });
  });

  it('uses a configured base address that includes the version', async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(200, { data: [{ embedding: [1], index: 0 }] }),
    );
    const embeddings = new VoyageEmbeddings({
      apiKey: 'key',
      model: 'voyage-3',
      baseUrl: 'https://proxy.example.com/v1',
    });

    await embeddings.embedQuery('hello');

    expect(fetchMock.mock.calls[0][0]).toBe(
      'https://proxy.example.com/v1/embeddings',
    );
  });

  it('sends documents in batches of 8 and keeps their order', async () => {
    fetchMock.mockImplementation((_url: string, init: RequestInit) => {
      const { input } = JSON.parse(init.body as string) as { input: string[] };
      // Returned out of order, to check the index is what decides
      const data = input
        .map((text, index) => ({ embedding: [Number(text)], index }))
        .reverse();
      return Promise.resolve(jsonResponse(200, { data }));
    });
    const embeddings = new VoyageEmbeddings({
      apiKey: 'key',
      model: 'voyage-3',
    });
    const texts = Array.from({ length: 10 }, (_, i) => String(i));

    const vectors = await embeddings.embedDocuments(texts);

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(vectors).toEqual(texts.map((text) => [Number(text)]));
  });

  it("reports the API's error message and status", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(401, { detail: 'Provided API key is invalid.' }),
    );
    const embeddings = new VoyageEmbeddings({
      apiKey: 'bad',
      model: 'voyage-3',
      maxRetries: 0,
    });

    await expect(embeddings.embedQuery('hello')).rejects.toMatchObject({
      message: 'Voyage AI API error (HTTP 401): Provided API key is invalid.',
      status: 401,
    });
  });

  it('refuses to be built without an API key', () => {
    expect(
      () => new VoyageEmbeddings({ apiKey: '', model: 'voyage-3' }),
    ).toThrow('Voyage AI API key not found');
  });
});
