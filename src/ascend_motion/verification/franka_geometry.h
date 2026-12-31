#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Base link=0. Joint index triples: parent, child, joint number (0..6,
   -1 fixed, -2 prismatic finger). All f64 matrices are 3x3 row major. */
void* fc_create(int32_t links, int32_t joints, const int32_t* joint_indices,
                const double* offsets_rotations_axes, double finger,
                int32_t spheres, const int32_t* sphere_links, const double* centers_radii,
                int32_t pairs, const int32_t* pair_indices, const double* pair_radius_sums,
                int32_t boxes, const double* centers_rotations_half_extents,
                const double* joint_motion_world_self);
void fc_free(void* handle);
const char* fc_last_error(void);
int fc_clear(const void* handle,int32_t n,const double* q,double* world_self);
/* nseg=-1 all edges including full-path singleton; nseg=0 empty subset.
   mode=0 canonical nearer endpoint, 1 sharper cone. Returns 0 on success.
   counts = certified, samples incl. unique queried endpoints, levels evaluated,
   unresolved. Distances = minimum sampled world,self and minimum accepted leaf
   bounds world,self; bounds on an uncertified result cover accepted leaves only. */
int fc_direct(const void* handle,int32_t n,const double* q,int32_t nseg,
              const int32_t* segments,int32_t mode,int32_t* counts,double* distances);
#ifdef __cplusplus
}
#endif
