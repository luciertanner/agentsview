package clickhouse

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.kenn.io/agentsview/internal/db"
	"go.kenn.io/agentsview/internal/dbtest"
)

func TestCheckNewScope(t *testing.T) {
	t.Parallel()
	local := dbtest.OpenTestDB(t)
	dbtest.SeedSession(t, local, "a", "alpha")
	dbtest.SeedSession(t, local, "b", "beta")
	dbtest.SeedSession(t, local, "trashed", "trash")
	require.NoError(t, local.SoftDeleteSession(t.Context(), "trashed"))
	empty := dbtest.OpenTestDB(t)

	for _, tt := range []struct {
		name              string
		local             *db.DB
		projects, exclude []string
		storedScope       string
		storedRun         fullPushRun
		wantErr           string
	}{
		{name: "no filter", local: local},
		{name: "known project", local: local, projects: []string{"NOPE", "", "alpha"}},
		{name: "exclude one", local: local, exclude: []string{"alpha"}},
		{name: "unknown project", local: local, projects: []string{"NOPE"}, wantErr: `(projects = ["NOPE"])`},
		{name: "empty name", local: local, projects: []string{""}, wantErr: `(projects = [""])`},
		{name: "only trashed sessions", local: local, projects: []string{"trash"}},
		{
			name: "exclude all", local: local, exclude: []string{"alpha", "beta", "trash"},
			wantErr: `(exclude_projects = ["alpha" "beta" "trash"])`,
		},
		{
			name: "scope already in the mirror", local: local, projects: []string{"NOPE"},
			storedScope: db.CanonicalPushScope([]string{"NOPE"}, nil),
		},
		{
			name: "unfinished push with this filter", local: local, projects: []string{"NOPE"},
			storedRun: fullPushRun{Version: 1, Scope: db.CanonicalPushScope([]string{"NOPE"}, nil)},
		},
		{
			name: "unfinished push with another filter", local: local, projects: []string{"NOPE"},
			storedRun: fullPushRun{Version: 1, Scope: db.CanonicalPushScope([]string{"beta"}, nil)},
			wantErr:   `(projects = ["NOPE"])`,
		},
		{name: "empty archive", local: empty, projects: []string{"NOPE"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &Sync{local: tt.local, projects: tt.projects, excludeProjects: tt.exclude}
			var storedRun string
			if tt.storedRun != (fullPushRun{}) {
				var err error
				storedRun, err = tt.storedRun.encode()
				require.NoError(t, err)
			}
			err := s.checkNewScope(t.Context(), tt.storedScope, storedRun)
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			assert.ErrorContains(t, err, tt.wantErr)
		})
	}
}
