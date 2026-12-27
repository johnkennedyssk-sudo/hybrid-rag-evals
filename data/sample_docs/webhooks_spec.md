# Webhook Delivery Spec
Webhooks use exponential backoff starting at 2 seconds.
The maximum retry timeout for webhook delivery is 30 seconds.
Failed deliveries after 5 attempts are moved to the dead-letter queue.
