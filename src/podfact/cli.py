import asyncio
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from podfact.config import Settings
from podfact.db.models import (
    Audio,
    Claim,
    Job,
    JobStatus,
    Segment,
    Source,
    Verdict,
)

app = typer.Typer(help="PodFact - Podcast Fact-Checking Tool")
console = Console()


def get_settings() -> Settings:
    return Settings()


async def _init_db(settings: Settings) -> None:
    from podfact.db.engine import init_db

    await init_db(settings)


async def _create_and_run_job(
    audio_path_or_url: str,
    settings: Settings,
    debug_dir: Path | None = None,
) -> tuple[str, bool]:
    """Create a new job or resume an existing one. Returns (job_id, was_existing)."""
    from podfact.pipeline import run_pipeline

    engine = create_async_engine(settings.database_url, echo=False)
    async with AsyncSession(engine) as session:
        result = await session.exec(
            select(Job).where(Job.audio_path_or_url == audio_path_or_url)
        )
        existing = result.one_or_none()

        if existing and existing.status == JobStatus.COMPLETED:
            job_id = existing.id
            await engine.dispose()
            return job_id, True

        if existing:
            # Resume a failed/in-progress job
            job_id = existing.id
            was_existing = True
        else:
            # Create new job
            job = Job(audio_path_or_url=audio_path_or_url)
            session.add(job)
            await session.commit()
            await session.refresh(job)
            job_id = job.id
            was_existing = False

    await engine.dispose()

    await run_pipeline(job_id, settings, debug_dir=debug_dir)
    return job_id, was_existing


async def _get_job(job_id: str, settings: Settings) -> Job | None:
    engine = create_async_engine(settings.database_url, echo=False)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        result = await session.exec(select(Job).where(Job.id == job_id))
        job = result.one_or_none()
    await engine.dispose()
    return job


async def _get_results(job_id: str, settings: Settings) -> dict | None:
    engine = create_async_engine(settings.database_url, echo=False)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        job = (await session.exec(select(Job).where(Job.id == job_id))).one_or_none()
        if not job:
            return None

        audio = (
            await session.exec(select(Audio).where(Audio.job_id == job_id))
        ).one_or_none()

        claims_data = []
        if audio:
            segments = (
                await session.exec(select(Segment).where(Segment.audio_id == audio.id))
            ).all()

            for segment in segments:
                claims = (
                    await session.exec(select(Claim).where(Claim.segment_id == segment.id))
                ).all()

                for claim in claims:
                    verdict = (
                        await session.exec(
                            select(Verdict).where(Verdict.claim_id == claim.id)
                        )
                    ).one_or_none()
                    sources = (
                        await session.exec(
                            select(Source).where(Source.claim_id == claim.id)
                        )
                    ).all()

                    claims_data.append({
                        "claim": claim,
                        "verdict": verdict,
                        "sources": sources,
                        "segment_topic": segment.topic,
                    })

    await engine.dispose()

    return {
        "job": job,
        "audio": audio,
        "claims": claims_data,
    }


@app.command()
def submit(
    audio_url: str = typer.Argument(help="URL to the audio file"),
    wait: bool = typer.Option(False, "--wait", "-w", help="Wait for completion and show results"),
    debug_dir: Path | None = typer.Option(
        None, "--debug-dir", help="Directory to write debug files for agent interactions"
    ),
) -> None:
    """Submit a new fact-checking job."""
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    settings = get_settings()
    asyncio.run(_init_db(settings))

    if debug_dir:
        console.print(f"[dim]Debug output will be written to: {debug_dir}[/dim]")

    console.print(f"[bold]Submitting job for:[/bold] {audio_url}")
    start = time.time()
    job_id, was_existing = asyncio.run(_create_and_run_job(audio_url, settings, debug_dir=debug_dir))
    elapsed = time.time() - start

    if was_existing and elapsed < 1.0:
        console.print(f"[cyan]Reusing existing completed job.[/cyan]")
    else:
        console.print(f"\n[green]Job completed in {elapsed:.1f}s[/green]")

    console.print(f"[bold]Job ID:[/bold] {job_id}")

    if wait:
        _show_results(job_id, settings)


@app.command()
def status(
    job_id: str = typer.Argument(help="Job ID to check"),
) -> None:
    """Check the status of a fact-checking job."""
    settings = get_settings()
    job = asyncio.run(_get_job(job_id, settings))

    if not job:
        console.print(f"[red]Job {job_id} not found.[/red]")
        raise typer.Exit(1)

    color = {
        JobStatus.COMPLETED: "green",
        JobStatus.FAILED: "red",
    }.get(job.status, "yellow")

    console.print(f"[bold]Job ID:[/bold] {job.id}")
    console.print(f"[bold]Status:[/bold] [{color}]{job.status.value}[/{color}]")
    console.print(f"[bold]Audio Path or URL:[/bold] {job.audio_path_or_url}")
    console.print(f"[bold]Created:[/bold] {job.created_at}")
    console.print(f"[bold]Updated:[/bold] {job.updated_at}")
    if job.error_message:
        console.print(f"[bold red]Error:[/bold red] {job.error_message}")


def _show_results(job_id: str, settings: Settings) -> None:
    data = asyncio.run(_get_results(job_id, settings))

    if not data:
        console.print(f"[red]Job {job_id} not found.[/red]")
        return

    job = data["job"]
    audio = data["audio"]
    claims = data["claims"]

    if job.status != JobStatus.COMPLETED:
        console.print(f"[yellow]Job is still {job.status.value}. Results may be incomplete.[/yellow]")

    if audio:
        console.print(f"\n[bold]Audio duration:[/bold] {audio.duration_seconds:.0f}s")

    if not claims:
        console.print("[dim]No claims extracted.[/dim]")
        return

    console.print(f"[bold]Claims found:[/bold] {len(claims)}\n")

    table = Table(show_header=True, header_style="bold")
    table.add_column("#", style="dim", width=4)
    table.add_column("Claim", width=40)
    table.add_column("Verdict", width=12)
    table.add_column("Conf.", width=6)
    table.add_column("Explanation", width=50)
    table.add_column("Sources", width=8)

    verdict_colors = {
        "true": "green",
        "false": "red",
        "misleading": "yellow",
        "unverified": "dim",
    }

    for i, item in enumerate(claims, 1):
        verdict = item["verdict"]
        sources = item["sources"]

        if verdict:
            color = verdict_colors.get(verdict.label.value, "white")
            verdict_text = f"[{color}]{verdict.label.value}[/{color}]"
            conf_text = f"{verdict.confidence:.0%}"
            explanation = verdict.explanation[:500] + ("..." if len(verdict.explanation) > 500 else "")
        else:
            verdict_text = "[dim]pending[/dim]"
            conf_text = "-"
            explanation = ""

        table.add_row(
            str(i),
            item["claim"].text[:500],
            verdict_text,
            conf_text,
            explanation,
            str(len(sources)),
        )

    console.print(table)


@app.command()
def results(
    job_id: str = typer.Argument(help="Job ID to show results for"),
) -> None:
    """Show fact-checking results for a completed job."""
    settings = get_settings()
    _show_results(job_id, settings)


if __name__ == "__main__":
    app()
