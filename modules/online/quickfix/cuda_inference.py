import torch


RETRIEVAL_CORRECTION_CONTRACT = (
    "fixed-current-slice-coordinate-batch-quickfix-retrieval-correction-v5"
)


def make_fixed_query_batch(
    batch_size,
    num_users,
    num_services,
    horizon,
    input_seed,
    device,
):
    """Return one deterministic batch of unique coordinates at the horizon end."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(input_seed)
    flat_indices = torch.randperm(
        num_users * num_services,
        generator=generator,
    )[:batch_size]
    query_time = torch.full(
        (batch_size,),
        horizon - 1,
        dtype=torch.long,
        device=device,
    )
    query_user = torch.div(
        flat_indices,
        num_services,
        rounding_mode="floor",
    ).to(device)
    query_service = torch.remainder(flat_indices, num_services).to(device)
    return query_time, query_user, query_service


def online_memory_size(density, horizon, num_users, num_services, batch_size):
    observed_entries = int(density * horizon * num_users * num_services)
    return observed_entries // batch_size * batch_size


class FaissQuickFixInference:
    """QuickFix retrieval and correction with the production FAISS memory.

    Cache construction, memory append, and FAISS index training/insertion happen
    in ``__init__``. ``prepare`` runs the predictor and transfers its hidden
    representation to CPU. The timed call starts with CPU FAISS query encoding
    and search, then performs aggregation and the final CUDA correction.
    """

    def __init__(
        self,
        predictor,
        error_memory,
        query_time,
        query_user,
        query_service,
        memory_size,
        topk,
        generator,
    ):
        self.predictor = predictor
        self.error_memory = error_memory
        self.query_time = query_time
        self.query_user = query_user
        self.query_service = query_service
        self.topk = topk

        memory_time = torch.randint(
            predictor.config.num_preds,
            (memory_size,),
            generator=generator,
            device=query_time.device,
        )
        memory_user = torch.randint(
            predictor.config.num_users,
            (memory_size,),
            generator=generator,
            device=query_time.device,
        )
        memory_service = torch.randint(
            predictor.config.num_servs,
            (memory_size,),
            generator=generator,
            device=query_time.device,
        )
        memory_target = torch.rand(
            memory_size,
            generator=generator,
            device=query_time.device,
        )
        with torch.inference_mode():
            memory_output = predictor.predict_forward(
                memory_time,
                memory_user,
                memory_service,
            )
        error_memory.append(
            memory_output["hidden"],
            memory_target,
            memory_output["preds"],
        )
        error_memory.set_ready()

    def prepare(self):
        output = self.predictor.predict_forward(
            self.query_time,
            self.query_user,
            self.query_service,
        )
        self.query_hidden = output["hidden"].detach().cpu().numpy()
        self.query_prediction = output["preds"]

    def __call__(self):
        compensation, lmdas = self.error_memory.correction_from_numpy(
            self.query_hidden,
            self.topk,
        )
        return lmdas * compensation + (1.0 - lmdas) * self.query_prediction
