import pytest
import torch

from lingbotvla.models.vla.lingbot_vla.rtc_conditioning import (
    apply_rtc_conditioning,
    prepare_rtc_conditioning,
)


def test_known_actions_follow_fixed_noise_path_and_finish_exactly():
    noise = torch.tensor([[[0.8, -0.5], [0.2, 0.4]]])
    actions = torch.tensor([[[0.1, 0.9], [0.3, -0.2]]])
    mask = torch.tensor([[[True, False], [True, False]]])
    conditioning = prepare_rtc_conditioning(noise, actions, mask)
    intermediate = apply_rtc_conditioning(torch.zeros_like(noise), torch.tensor(0.5), conditioning)
    assert torch.allclose(intermediate[mask], ((noise + actions) / 2)[mask])
    assert torch.count_nonzero(intermediate[~mask]) == 0
    final = apply_rtc_conditioning(torch.ones_like(noise), torch.tensor(-0.01), conditioning)
    assert torch.equal(final[mask], actions[mask])
    assert torch.equal(final[~mask], torch.ones_like(noise)[~mask])


def test_rtc_is_optional_and_rejects_bad_constraints():
    noise = torch.zeros(1, 2, 3)
    assert prepare_rtc_conditioning(noise, None, None) is None
    assert apply_rtc_conditioning(noise, torch.tensor(0.5), None) is noise
    with pytest.raises(ValueError, match="both"):
        prepare_rtc_conditioning(noise, noise, None)
    with pytest.raises(ValueError, match="shapes"):
        prepare_rtc_conditioning(noise, noise[:, :1], torch.zeros_like(noise, dtype=torch.bool))
    with pytest.raises(ValueError, match="boolean"):
        prepare_rtc_conditioning(noise, noise, noise)
