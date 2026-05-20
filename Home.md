Welcome to the dsa wiki!


```python
from vllm.config.weight_transfer import WeightTransferConfig
      print('__pydantic_fields__:', WeightTransferConfig.__pydantic_fields__)
      print()
      f = WeightTransferConfig.__pydantic_fields__['backend']
      print('field type:', type(f))
      print('annotation:', f.annotation)
      print('annotation type:', type(f.annotation))
      print()
      print('__annotations__:', WeightTransferConfig.__annotations__)
```