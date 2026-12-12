import { describe, it, expect } from 'vitest';
import { getApiBase, setApiBase } from './api/client';

describe('TSD-SHDT Dashboard Client Smoke Tests', () => {
  it('handles API base configuration cleanly', () => {
    expect(typeof getApiBase()).toBe('string');
    setApiBase('');
    expect(getApiBase()).toBe('');
  });
});
