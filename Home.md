Welcome to the dsa wiki!


```python
from vllm.config.weight_transfer import WeightTransferConfig
print('__pydantic_fields__:', WeightTransferConfig.__pydantic_fields__)
# __pydantic_fields__: {'backend': FieldInfo(annotation=Literal['nccl', 'ipc'], required=False, default='nccl', init=True, kw_only=False)}
print()
f = WeightTransferConfig.__pydantic_fields__['backend']
print('field type:', type(f))
# field type: <class 'pydantic.fields.FieldInfo'>
print('annotation:', f.annotation)
# annotation: typing.Literal['nccl', 'ipc']
print('annotation type:', type(f.annotation))
# annotation type: <class 'typing._LiteralGenericAlias'>
print()
print('__annotations__:', WeightTransferConfig.__annotations__)
# __annotations__: {'backend': typing.Literal['nccl', 'ipc']}



from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory
from vllm_ascend.distributed.weight_transfer.hccl_engine import (
    HCCLWeightTransferEngine,
)

WeightTransferEngineFactory._registry["nccl"] = lambda: HCCLWeightTransferEngine
```