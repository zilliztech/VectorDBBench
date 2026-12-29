from qdrant_client import QdrantClient
from qdrant_client.conversions.conversion import GrpcToRest, RestToGrpc
from qdrant_client.http import models


def query_ids(
    client: QdrantClient,
    *,
    collection_name: str,
    query: list[float],
    limit: int,
    query_filter: models.Filter | None,
    search_params: models.SearchParams,
    timeout: int | None,
    with_payload: bool = True,
) -> list[int | str]:
    # Older SDKs without DEFAULT_GRPC_TIMEOUT handle RPC deadlines differently.
    remote = getattr(client, "_client", None)
    if getattr(remote, "_prefer_grpc", False) is True and hasattr(remote, "DEFAULT_GRPC_TIMEOUT"):
        # Reuse the SDK's request conversion and channel, skipping per-hit ScoredPoint models.
        model = models.QueryRequest(
            query=query,
            limit=limit,
            filter=query_filter,
            params=search_params,
            with_payload=with_payload,
            with_vector=False,
        )
        request = RestToGrpc.convert_query_request(model, collection_name)
        if timeout is not None:
            request.timeout = timeout
        response = client.grpc_points.Query(request, timeout=timeout if timeout is not None else remote._timeout)
        return [GrpcToRest.convert_point_id(hit.id) for hit in response.result]

    response = client.query_points(
        collection_name=collection_name,
        query=query,
        limit=limit,
        query_filter=query_filter,
        search_params=search_params,
        with_payload=with_payload,
        timeout=timeout,
    )
    return [hit.id for hit in response.points]
