"""Start the API: set up masked logging, then serve the app with uvicorn.

The container runs ``python -m proviso_api``. Logging is set up here rather
than when proviso_api.main is imported, so importing the app (as the tests do)
leaves logging alone. uvicorn is told not to install its own logging
(``log_config=None``), so its records, including the access log, go through
the same masked pipeline as everything else.
"""

from typing import Final

import uvicorn

from proviso_core.config import get_settings
from proviso_core.logs import configure_logging

# Listen on every interface inside the container; the load balancer, through
# its security group, is the only thing that can reach it.
HOST: Final = "0.0.0.0"
PORT: Final = 8000


def main() -> None:
    """Configure logging and run the API until the container stops."""
    configure_logging(get_settings())
    uvicorn.run(
        "proviso_api.main:app",
        host=HOST,
        port=PORT,
        # Behind CloudFront and the ALB: trust X-Forwarded-* for client details.
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_config=None,
    )


if __name__ == "__main__":
    main()
