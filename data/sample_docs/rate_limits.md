# API Rate Limits
Standard API keys allow 120 requests per minute per workspace.
Burst traffic up to 200 requests per minute is tolerated for 10 seconds.
Exceeding limits returns HTTP 429 with a Retry-After header.
