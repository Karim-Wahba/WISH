"""Model loading, prompt formats, image-token layout and attention hooks for the supported vision-language models."""
import inspect
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from PIL import Image

ONEVISION_ARCHS = ("LlavaOnevision2ForConditionalGeneration", "LLaVAOneVision1_5_ForConditionalGeneration")
OV15_ARCH = "LLaVAOneVision1_5_ForConditionalGeneration"


@dataclass(frozen=True)
class ModelInfo:
    """A tested checkpoint.

    Attributes:
        name: display name.
        family: architecture family, which decides the prompt format and image-token layout.
        released: month the Hugging Face checkpoint was published.
        resolution: input resolution, "native" for dynamic-resolution models.
        transformers: transformers version the checkpoint was tested with.
        since: first package version that supports the checkpoint.
    """

    name: str
    family: str
    released: str
    resolution: str
    transformers: str
    since: str


SUPPORTED_MODELS: Dict[str, ModelInfo] = {
    "llava-hf/llava-1.5-7b-hf": ModelInfo("LLaVA-1.5-7B", "llava", "2023-12", "336x336", "4.57", "1.0.0"),
    "llava-hf/bakLlava-v1-hf": ModelInfo("BakLLaVA-1", "llava", "2023-12", "336x336", "4.57", "1.0.0"),
    "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct": ModelInfo("LLaVA-OneVision-1.5-8B", "onevision", "2025-09", "native",
                                                          "4.57", "1.0.0"),
    "Qwen/Qwen3-VL-8B-Instruct": ModelInfo("Qwen3-VL-8B", "qwen3_vl", "2025-10", "native", "4.57", "1.0.0"),
    "zai-org/GLM-4.6V-Flash": ModelInfo("GLM-4.6V-Flash", "glm4v", "2025-12", "native", "5", "1.0.0"),
    "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct": ModelInfo("LLaVA-OneVision-2-8B", "onevision", "2026-05",
                                                                "native", "5", "1.0.0"),
}


class LayerCapture:
    """Forward hooks that keep each decoder layer's attention probabilities and output hidden state.

    The attention probabilities are taken from the attention module's output, so they keep their autograd graph.
    This requires attn_implementation="eager".
    """

    def __init__(self, layers):
        self.attentions, self.hidden_states, self._handles = {}, {}, []
        for idx, layer in enumerate(layers):
            if "output_attentions" in inspect.signature(layer.self_attn.forward).parameters:
                self._handles.append(layer.self_attn.register_forward_pre_hook(self._force_output_attentions,
                                                                               with_kwargs=True))
            self._handles.append(layer.self_attn.register_forward_hook(self._attention_hook(idx)))
            self._handles.append(layer.register_forward_hook(self._hidden_state_hook(idx)))

    @staticmethod
    def _force_output_attentions(module, args, kwargs):
        kwargs["output_attentions"] = True
        return args, kwargs

    def _attention_hook(self, idx):
        def hook(module, args, output):
            if output[1] is None:
                raise RuntimeError("the attention module returned no attention probabilities")
            self.attentions[idx] = output[1]
        return hook

    def _hidden_state_hook(self, idx):
        def hook(module, args, output):
            self.hidden_states[idx] = output if torch.is_tensor(output) else output[0]
        return hook

    def clear(self):
        self.attentions.clear()
        self.hidden_states.clear()

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class _Architecture:
    """Prompt format, vision inputs and image-token grid of one model family."""

    image_size: Optional[int] = None

    def __init__(self, model, processor):
        self.model, self.processor = model, processor

    @property
    def image_token_id(self) -> int:
        cfg = self.model.config
        tid = getattr(cfg, "image_token_id", None)
        return tid if tid is not None else cfg.image_token_index

    def format_prompt(self, instruction: str) -> str:
        raise NotImplementedError

    def build_inputs(self, image: Image.Image, prompt: str) -> dict:
        return self.processor(text=[prompt], images=[image], return_tensors="pt")

    def vision_kwargs(self, inputs) -> dict:
        return {"pixel_values": inputs["pixel_values"]}

    def step_kwargs(self, vision_kwargs: dict, seq_len: int) -> dict:
        return vision_kwargs

    def stop_token_ids(self) -> set:
        tok = self.processor.tokenizer
        return {i for i in (tok.eos_token_id, getattr(tok, "pad_token_id", None)) if i is not None}

    def grid_size(self, inputs, num_image_tokens: int) -> Tuple[int, int]:
        side = int(round(num_image_tokens ** 0.5))
        if side * side != num_image_tokens:
            raise ValueError(f"{num_image_tokens} image tokens do not form a square grid")
        return side, side


class _LlavaArchitecture(_Architecture):
    """LLaVA-1.5 and BakLLaVA. The image is resized to 336 x 336 so that the processor keeps all of it."""

    image_size = 336

    def format_prompt(self, instruction):
        return f"USER: <image>\n{instruction} ASSISTANT:"

    def build_inputs(self, image, prompt):
        return self.processor(text=prompt, images=image, return_tensors="pt")


class _Qwen3VLArchitecture(_Architecture):
    """Qwen3-VL at native resolution."""

    def format_prompt(self, instruction):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def vision_kwargs(self, inputs):
        return {"pixel_values": inputs["pixel_values"], "image_grid_thw": inputs["image_grid_thw"]}

    def grid_size(self, inputs, num_image_tokens):
        merge = self.model.config.vision_config.spatial_merge_size
        _, gh, gw = inputs["image_grid_thw"][0].tolist()
        return gh // merge, gw // merge


class _OneVisionArchitecture(_Qwen3VLArchitecture):
    """LLaVA-OneVision-1.5 and LLaVA-OneVision-2, with a ChatML prompt."""

    def format_prompt(self, instruction):
        return ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                f"{instruction}<|im_end|>\n<|im_start|>assistant\n")

    def vision_kwargs(self, inputs):
        kw = super().vision_kwargs(inputs)
        if "patch_positions" in inputs:
            kw["patch_positions"] = inputs["patch_positions"]
        return kw


class _Glm4vArchitecture(_Architecture):
    """GLM-4.6V without thinking. The answer is the content of the answer box the model opens and closes."""

    def format_prompt(self, instruction):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False) + "<|begin_of_box|>"

    def vision_kwargs(self, inputs):
        kw = {"pixel_values": inputs["pixel_values"], "image_grid_thw": inputs["image_grid_thw"]}
        if "mm_token_type_ids" in inputs:
            kw["mm_token_type_ids"] = inputs["mm_token_type_ids"]
        return kw

    def step_kwargs(self, vision_kwargs, seq_len):
        mm = vision_kwargs.get("mm_token_type_ids")
        if mm is None or mm.shape[-1] == seq_len:
            return vision_kwargs
        pad = mm.new_zeros((mm.shape[0], seq_len - mm.shape[-1]))
        return {**vision_kwargs, "mm_token_type_ids": torch.cat([mm, pad], -1)}

    def stop_token_ids(self):
        return super().stop_token_ids() | {self.processor.tokenizer.convert_tokens_to_ids("<|end_of_box|>")}

    def grid_size(self, inputs, num_image_tokens):
        merge = self.processor.image_processor.merge_size
        _, gh, gw = inputs["image_grid_thw"][0].tolist()
        return gh // merge, gw // merge


FAMILIES = {"llava": "LLaVA-1.5", "qwen3_vl": "Qwen3-VL", "onevision": "LLaVA-OneVision", "glm4v": "GLM-4V"}


def _family(model_type: str, archs) -> Optional[str]:
    """Architecture family of a checkpoint from its config, or None if unsupported."""
    names = list(archs or [])
    if model_type.startswith("qwen3_vl") or any(a.startswith("Qwen3VL") for a in names):
        return "qwen3_vl"
    if model_type.startswith("llava_onevision2") or any(a in ONEVISION_ARCHS for a in names):
        return "onevision"
    if model_type.startswith("glm4v") or any(a.startswith("Glm4v") for a in names):
        return "glm4v"
    if model_type == "llava" or "LlavaForConditionalGeneration" in names:
        return "llava"
    return None


_ARCHITECTURES = {"llava": _LlavaArchitecture, "qwen3_vl": _Qwen3VLArchitecture, "onevision": _OneVisionArchitecture,
                  "glm4v": _Glm4vArchitecture}


def _select_architecture(model, processor) -> _Architecture:
    name = type(model).__name__
    model_type = getattr(model.config, "model_type", "") or ""
    family = _family(model_type, [name])
    if family is None:
        raise ValueError(f"unsupported architecture {name} (model_type={model_type!r})")
    return _ARCHITECTURES[family](model, processor)


class VLM:
    """A vision-language model with the parts WISH uses: decoder layers, final norm, LM head and prompt format."""

    def __init__(self, model, processor):
        self.model, self.processor = model, processor
        self.arch = _select_architecture(model, processor)
        if model.config._attn_implementation != "eager":
            raise ValueError("WISH needs attention probabilities: load the model with attn_implementation='eager'")
        for name, param in model.named_parameters():
            param.requires_grad = "language_model" in name
        self.language_model = model.model.language_model
        self.layers = self.language_model.layers
        self.norm = self.language_model.norm
        self.lm_head = model.lm_head
        self.tokenizer = processor.tokenizer

    @classmethod
    def from_pretrained(cls, model_name: str, device: str = "cuda", dtype: Optional[torch.dtype] = None,
                        trust_remote_code: Optional[bool] = None) -> "VLM":
        """Load a supported checkpoint by Hugging Face id or local path.

        Args:
            model_name: Hugging Face id or local directory.
            device: device or device map passed to `from_pretrained`.
            dtype: model dtype; bfloat16 for native-resolution models and float16 for LLaVA by default.
            trust_remote_code: run the checkpoint's own modelling code. By default this is enabled only for
                LLaVA-OneVision, which ships its model code with the checkpoint.
        """
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor
        from transformers import PretrainedConfig

        config_dict, _ = PretrainedConfig.get_config_dict(model_name)
        model_type = config_dict.get("model_type") or ""
        archs = config_dict.get("architectures") or []
        family = _family(model_type, archs)
        if family is None:
            raise ValueError(f"{model_name}: unsupported architecture {archs or model_type!r}. "
                             f"Supported families: {', '.join(FAMILIES.values())}")
        if model_name not in SUPPORTED_MODELS:
            warnings.warn(f"{model_name} is not a tested checkpoint. It belongs to the {FAMILIES[family]} family and "
                          "should work like the tested models of that family, but its maps have not been validated.",
                          stacklevel=2)
        is_onevision = family == "onevision"
        is_ov15 = OV15_ARCH in archs
        is_glm = family == "glm4v"
        native = family != "llava"
        if (is_glm or model_type.startswith("llava_onevision2")) and int(transformers.__version__.split(".")[0]) < 5:
            raise RuntimeError(f"{model_name} requires transformers 5 (pip install -r requirements-tf5.txt), "
                               f"found {transformers.__version__}")
        if trust_remote_code is None:
            trust_remote_code = is_onevision
        dtype = dtype or (torch.bfloat16 if native else torch.float16)

        config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if is_ov15 and not hasattr(config.text_config, "pad_token_id"):
            config.text_config.pad_token_id = None
        if is_onevision:
            config._attn_implementation = "eager"
            if hasattr(config, "text_config"):
                config.text_config._attn_implementation = "eager"
                config.text_config._attn_implementation_internal = "eager"

        loader = AutoModelForCausalLM if is_ov15 else AutoModelForImageTextToText
        model = loader.from_pretrained(model_name, config=config if is_onevision else None,
                                       attn_implementation="eager", dtype=dtype, device_map=device,
                                       trust_remote_code=trust_remote_code)
        model.eval()
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if is_ov15:
            slow = AutoProcessor.from_pretrained(model_name, trust_remote_code=trust_remote_code, use_fast=False)
            slow.tokenizer = processor.tokenizer
            processor = slow
        if not native:
            processor.patch_size = model.config.vision_config.patch_size
            processor.vision_feature_select_strategy = model.config.vision_feature_select_strategy
        return cls(model, processor)
