from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session, joinedload

from app.database import get_db
from app.models.db_models import GenerationRequest, TrainingCheckpoint
from app.schemas import (
    GenerateImageRequest,
    GenerationRequestHistoryOut,
    GeneratedImageResponse,
)
from app.services.generator_service import GeneratorService

router = APIRouter(prefix="/api", tags=["generation"])
service = GeneratorService()


@router.post("/generate", response_model=GeneratedImageResponse)
def generate(payload: GenerateImageRequest, db: Session = Depends(get_db)):
    training_checkpoint = None
    checkpoint_path = None

    if payload.checkpoint_id is not None:
        training_checkpoint = db.get(TrainingCheckpoint, payload.checkpoint_id)
        if training_checkpoint is None:
            raise HTTPException(status_code=404, detail="Checkpoint not found")
        checkpoint_path = training_checkpoint.generator_path
    else:
        training_checkpoint = (
            db.query(TrainingCheckpoint)
            .order_by(TrainingCheckpoint.epoch.desc())
            .first()
        )
        checkpoint_path = training_checkpoint.generator_path if training_checkpoint else None

    image_url, generator_mode, output_width, output_height = service.generate_image(
        category=payload.category,
        seed=payload.seed,
        condition_strength=payload.condition_strength,
        truncation_psi=payload.truncation_psi,
        saturation=payload.saturation,
        checkpoint_path=checkpoint_path,
    )

    generation_request = GenerationRequest(
        checkpoint_id=training_checkpoint.id if training_checkpoint else None,
        category=payload.category,
        seed=payload.seed,
        condition_strength=payload.condition_strength,
        truncation_psi=payload.truncation_psi,
        saturation=payload.saturation,
        output_path=image_url,
        output_width=output_width,
        output_height=output_height,
        status="done",
        generator_mode=generator_mode,
    )
    db.add(generation_request)
    db.commit()
    db.refresh(generation_request)

    return GeneratedImageResponse(
        id=generation_request.id,
        image_url=image_url,
        category=generation_request.category,
        seed=generation_request.seed,
        checkpoint_id=generation_request.checkpoint_id,
        checkpoint_epoch=training_checkpoint.epoch if training_checkpoint else None,
        generator_mode=generation_request.generator_mode,
        output_width=generation_request.output_width,
        output_height=generation_request.output_height,
        status=generation_request.status,
        created_at=generation_request.created_at,
    )


@router.get("/generations", response_model=list[GenerationRequestHistoryOut])
def list_generations(limit: int = 12, db: Session = Depends(get_db)):
    query = (
        db.query(GenerationRequest)
        .options(joinedload(GenerationRequest.training_checkpoint))
        .order_by(GenerationRequest.created_at.desc())
    )
    return query.limit(limit).all()
