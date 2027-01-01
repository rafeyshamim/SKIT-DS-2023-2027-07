import { afterEach, describe, expect, it, vi } from 'vitest';
import { analyseScan, errorText, fetchRecentScans } from './client.js';

const answer = (status, body) => ({ ok: status < 400, status, json: async () => body });
afterEach(() => vi.unstubAllGlobals());

describe('errorText', () => {
  it('reads the error formats of the backend', () => {
    expect(errorText({ detail: 'No CT images' }, 422)).toBe('No CT images');
    expect(errorText({ detail: [{ msg: 'Field required' }] }, 422)).toBe('Field required');
    expect(errorText(null, 500)).toMatch(/500/);
  });
});

describe('backend calls', () => {
  it('uses the routes of the backend', async () => {
    const fetch = vi.fn().mockResolvedValue(answer(200, { items: [1, 2, 3, 4, 5, 6] }));
    vi.stubGlobal('fetch', fetch);
    expect(await fetchRecentScans()).toHaveLength(5);
    await analyseScan(7, { z: 1, y: 2, x: 3 });
    expect(fetch.mock.calls[0][0]).toMatch(/\/api\/v1\/scans$/);
    expect(fetch.mock.calls[1][0]).toMatch(/\/api\/v1\/inference\/scans\/7\/predict$/);
    expect(JSON.parse(fetch.mock.calls[1][1].body)).toEqual({ nodule_center_voxel: { z: 1, y: 2, x: 3 } });
  });
  it('shows the message of the backend', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(answer(422, { detail: 'Only one slice' })));
    await expect(analyseScan(7, null)).rejects.toThrow('Only one slice');
  });
});
