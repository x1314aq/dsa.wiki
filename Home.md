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


```plaintext
-        if not self._weight_update_active:
-            raise RuntimeError(
-                "start_weight_update must be called before update_weights."
+        # Compatibility: old vLLM API calls update_weights as a self-contained
+        # operation (no separate start/finish).  New API requires
+        # start_weight_update first.  Detect which path we are on.
+        standalone = not self._weight_update_active
+        if standalone:
+            from vllm.model_executor.model_loader.reload import (
+                initialize_layerwise_reload,
             )
 
+            model = self.model_runner.model
+            with torch.device(self.device):
+                initialize_layerwise_reload(model)
+            is_checkpoint_format = True
+        else:
+            is_checkpoint_format = self._is_checkpoint_format
+
         typed_update_info = self.weight_transfer_engine.parse_update_info(
             update_info
         )
@@ -854,7 +865,7 @@ class NPUWorker(WorkerBase):
         model = self.model_runner.model
 
         with torch.device(self.device):
-            if self._is_checkpoint_format:
+            if is_checkpoint_format:
                 self.weight_transfer_engine.receive_weights(
                     typed_update_info,
                     load_weights=model.load_weights,
@@ -874,6 +885,14 @@ class NPUWorker(WorkerBase):
 
         torch.accelerator.synchronize()
 
+        if standalone:
+            from vllm.model_executor.model_loader.reload import (
+                finalize_layerwise_reload,
+            )
+
+            with torch.device(self.device):
+                finalize_layerwise_reload(model)
+
```