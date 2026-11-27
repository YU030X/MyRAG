from __future__ import annotations

import uvicorn

from myrag.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "myrag.app:create_app",
        factory=True,
        host=settings.myrag_host,
        port=settings.myrag_port,
    )


if __name__ == "__main__":
    main()
