from prometheus_client import Counter, Histogram, Gauge

METRICS = {
    'requests_total': Counter(
        'llm_requests_total', 
        'Total number of inference requests', 
        ['model', 'engine']
    ),
    'latency_seconds': Histogram(
        'llm_inference_latency_seconds', 
        'End-to-end request latency', 
        ['model'],
        buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    ),
    'tokens_generated': Counter(
        'llm_tokens_generated_total', 
        'Total tokens generated', 
        ['model']
    ),
    'active_requests': Gauge(
        'llm_active_requests', 
        'Number of currently processing requests'
    ),
    'errors_total': Counter(
        'llm_errors_total',
        'Total errors',
        ['type']
    )
}
